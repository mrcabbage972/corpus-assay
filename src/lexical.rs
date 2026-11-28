//! Lexical candidate channel (experimental, report-only): rare-feature containment.
//!
//! Finds sub-documents that hold most of a protected item's rare words and word
//! pairs, the trace a reworded copy leaves when it shares too few n-grams for the
//! n-gram channel. It reports candidates; it never flags a document.
//!
//! An item's *features* come from its normalized tokens (the scanner's own
//! normalization, [`normalize_text_rust`], field separators dropped):
//!
//! - `u`: a distinct token;
//! - `p`: an unordered pair of different tokens at most `pair_reach` positions apart;
//! - `n`: an unordered pair of distinct number tokens (all ASCII digits) anywhere in
//!   the item.
//!
//! At build time a feature held by more than `max(2, max_share · N)` items, or by
//! more than `max_df` items, is dropped: common words carry no evidence and would
//! make every lookup slow. A kept feature `f` weighs `factor(kind) · (1 + ln((N+1) /
//! (df(f)+1)))` (factors `u` 1, `p` 0.2, `n` 2), and each item's weights are
//! normalized to sum to 1. `<index>.lexical` stores, per feature, the items that hold
//! it with that normalized weight.
//!
//! At scan time a sub-document's tokens are cut into windows of `window` tokens
//! (stride `stride`, plus a last window aligned to the end). Within a window each
//! distinct feature adds its weight to every item that holds it. A window counts for
//! an item only when it matches at least `min_features` of the item's distinct
//! features; the item's score is its best such window. Items scoring at least
//! `threshold` are the sub-document's candidates, strongest first.
//!
//! File layout (little endian): the `CAFMTv1` header (file type
//! [`FileType::LexicalPostings`], `record_count` = K feature keys); `u64` length and
//! the JSON metadata (parameters, vocabulary, provenance); K sorted `u64` feature
//! keys; K+1 `u64` posting offsets; then the postings, `(u32 item, f32 weight)`.

use crate::exact::FieldValue;
use crate::formats::{read_header_optional, write_header, FileType};
use crate::text::{get_word_re, normalize_text_rust, FIELD_SEPARATOR};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use hashbrown::HashMap;
use once_cell::sync::Lazy;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

pub const LEXICAL_FORMAT_VERSION: u32 = 1;
pub const DEFAULT_WINDOW: usize = 64;
pub const DEFAULT_STRIDE: usize = 32;
pub const DEFAULT_PAIR_REACH: usize = 6;
const FACTOR_U: f64 = 1.0;
const FACTOR_P: f64 = 0.2;
const FACTOR_N: f64 = 2.0;

const KIND_U: u64 = 1;
const KIND_N: u64 = 2;
const KIND_P: u64 = 3;
const ID_BITS: u64 = 30;
const ID_MASK: u64 = (1 << ID_BITS) - 1;

/// Key of a feature: its kind and one or two token ids (unordered for pairs).
#[inline]
fn key(kind: u64, mut a: u32, mut b: u32) -> u64 {
    if b != 0 && a > b {
        std::mem::swap(&mut a, &mut b);
    }
    (kind << 60) | ((a as u64) << ID_BITS) | b as u64
}

#[inline]
fn is_number(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|c| c.is_ascii_digit())
}

/// Distinct feature keys of a token-id sequence (ids >= 1; 0 = no id), in the
/// order: tokens, number pairs, word pairs. `out` is cleared first.
fn item_features(ids: &[u32], is_num: &[bool], pair_reach: usize, out: &mut Vec<u64>) {
    out.clear();
    out.extend(ids.iter().filter(|&&a| a != 0).map(|&a| key(KIND_U, a, 0)));
    let mut nums: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|&a| a != 0 && is_num[a as usize])
        .collect();
    nums.sort_unstable();
    nums.dedup();
    for i in 0..nums.len() {
        for j in i + 1..nums.len() {
            out.push(key(KIND_N, nums[i], nums[j]));
        }
    }
    for i in 0..ids.len() {
        let a = ids[i];
        if a == 0 {
            continue;
        }
        for &b in &ids[i + 1..ids.len().min(i + pair_reach + 1)] {
            if b != 0 && b != a {
                out.push(key(KIND_P, a, b));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
}

#[derive(Deserialize)]
struct Meta {
    format_version: u32,
    n_items: u32,
    window: usize,
    stride: usize,
    pair_reach: usize,
    vocab: Vec<String>,
    normalization_config_sha: String,
}

/// A loaded `.lexical` sidecar.
pub struct LexicalIndex {
    n_items: u32,
    window: usize,
    stride: usize,
    pair_reach: usize,
    /// Token -> id (ids start at 1).
    vocab: HashMap<String, u32>,
    is_num: Vec<bool>,
    /// Feature key -> range of `postings`.
    offsets: HashMap<u64, (u32, u32)>,
    postings: Vec<(u32, f32)>,
    pub normalization_config_sha: String,
}

/// One candidate item of a sub-document.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub item: u32,
    pub score: f32,
    /// Distinct features matched in the best window.
    pub features: u32,
    /// Token range `[start, end)` of the best window, in the normalized tokens.
    pub window: (u32, u32),
}

/// Scan-time thresholds.
#[derive(Clone, Copy, Debug)]
pub struct LexicalParams {
    pub threshold: f32,
    pub min_features: u32,
    pub max_candidates: usize,
}

/// Per-sub-document buffers, reused across sub-documents.
#[derive(Default)]
pub struct LexicalScratch {
    score: Vec<f32>,
    hits: Vec<u32>,
    best: Vec<f32>,
    best_features: Vec<u32>,
    best_window: Vec<(u32, u32)>,
    touched: Vec<u32>,
    seen: Vec<u32>,
    ids: Vec<u32>,
    words: Vec<u32>,
    numbers: Vec<u32>,
    pairs: Vec<u64>,
}

impl LexicalIndex {
    pub fn open(path: &str) -> Result<Self, String> {
        let file =
            File::open(path).map_err(|e| format!("Cannot open lexical index '{}': {}", path, e))?;
        let mut r = BufReader::new(file);
        let header = read_header_optional(&mut r, Some(FileType::LexicalPostings))
            .map_err(|e| format!("Invalid lexical index '{}': {}", path, e))?
            .ok_or_else(|| format!("'{}' is not a lexical index (no CAFMTv1 header)", path))?;
        let n_keys = header.record_count as usize;
        let meta_len = r.read_u64::<LittleEndian>().map_err(|e| e.to_string())? as usize;
        let mut meta_bytes = vec![0u8; meta_len];
        r.read_exact(&mut meta_bytes).map_err(|e| e.to_string())?;
        let meta: Meta = serde_json::from_slice(&meta_bytes)
            .map_err(|e| format!("Invalid lexical index metadata in '{}': {}", path, e))?;
        if meta.format_version != LEXICAL_FORMAT_VERSION {
            return Err(format!(
                "Lexical index '{}' has format version {}; this version reads {}. Rebuild it with build-lexical-index.",
                path, meta.format_version, LEXICAL_FORMAT_VERSION
            ));
        }
        if meta.window == 0 || meta.stride == 0 || meta.pair_reach == 0 {
            return Err(format!(
                "Lexical index '{}' has a zero window, stride or pair reach",
                path
            ));
        }
        let mut keys = vec![0u64; n_keys];
        r.read_u64_into::<LittleEndian>(&mut keys)
            .map_err(|e| e.to_string())?;
        let mut offs = vec![0u64; n_keys + 1];
        r.read_u64_into::<LittleEndian>(&mut offs)
            .map_err(|e| e.to_string())?;
        let n_postings = offs[n_keys] as usize;
        let mut postings = Vec::with_capacity(n_postings);
        for _ in 0..n_postings {
            let item = r.read_u32::<LittleEndian>().map_err(|e| e.to_string())?;
            let w = r.read_f32::<LittleEndian>().map_err(|e| e.to_string())?;
            if item >= meta.n_items {
                return Err(format!(
                    "Lexical index '{}' names item {} of {}",
                    path, item, meta.n_items
                ));
            }
            postings.push((item, w));
        }
        let mut offsets = HashMap::with_capacity(n_keys);
        for (k, key) in keys.iter().enumerate() {
            let (start, end) = (offs[k], offs[k + 1]);
            if end < start || end as usize > n_postings {
                return Err(format!(
                    "Lexical index '{}' has corrupt posting offsets",
                    path
                ));
            }
            offsets.insert(*key, (start as u32, (end - start) as u32));
        }
        let mut vocab = HashMap::with_capacity(meta.vocab.len());
        let mut is_num = Vec::with_capacity(meta.vocab.len() + 1);
        is_num.push(false);
        for (i, token) in meta.vocab.iter().enumerate() {
            is_num.push(is_number(token));
            vocab.insert(token.clone(), (i + 1) as u32);
        }
        Ok(LexicalIndex {
            n_items: meta.n_items,
            window: meta.window,
            stride: meta.stride,
            pair_reach: meta.pair_reach,
            vocab,
            is_num,
            offsets,
            postings,
            normalization_config_sha: meta.normalization_config_sha,
        })
    }

    #[inline]
    fn accumulate(&self, k: u64, sc: &mut LexicalScratch) {
        let Some(&(start, len)) = self.offsets.get(&k) else {
            return;
        };
        for &(item, w) in &self.postings[start as usize..(start + len) as usize] {
            let i = item as usize;
            if sc.hits[i] == 0 {
                sc.touched.push(item);
            }
            sc.score[i] += w;
            sc.hits[i] += 1;
        }
    }

    fn window(&self, ids: &[u32], start: usize, min_features: u32, sc: &mut LexicalScratch) {
        let mut words = std::mem::take(&mut sc.words);
        let mut numbers = std::mem::take(&mut sc.numbers);
        let mut pairs = std::mem::take(&mut sc.pairs);
        words.clear();
        numbers.clear();
        pairs.clear();
        for (i, &a) in ids.iter().enumerate() {
            if a == 0 {
                continue;
            }
            words.push(a);
            for &b in &ids[i + 1..ids.len().min(i + self.pair_reach + 1)] {
                if b != 0 && b != a {
                    pairs.push(key(KIND_P, a, b));
                }
            }
        }
        words.sort_unstable();
        words.dedup();
        for &a in &words {
            self.accumulate(key(KIND_U, a, 0), sc);
            if self.is_num[a as usize] {
                numbers.push(a);
            }
        }
        for i in 0..numbers.len() {
            for j in i + 1..numbers.len() {
                self.accumulate(key(KIND_N, numbers[i], numbers[j]), sc);
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        for &k in &pairs {
            self.accumulate(k, sc);
        }
        let span = (start as u32, (start + ids.len()) as u32);
        for idx in 0..sc.touched.len() {
            let i = sc.touched[idx] as usize;
            if sc.hits[i] >= min_features && sc.score[i] > sc.best[i] {
                if sc.best[i] == 0.0 {
                    sc.seen.push(i as u32);
                }
                sc.best[i] = sc.score[i];
                sc.best_features[i] = sc.hits[i];
                sc.best_window[i] = span;
            }
            sc.score[i] = 0.0;
            sc.hits[i] = 0;
        }
        sc.touched.clear();
        sc.words = words;
        sc.numbers = numbers;
        sc.pairs = pairs;
    }

    /// Candidates of one sub-document, from its normalized tokens, into `out`
    /// (cleared first), strongest first then by item id.
    pub fn score<S: AsRef<str>>(
        &self,
        tokens: &[S],
        params: &LexicalParams,
        sc: &mut LexicalScratch,
        out: &mut Vec<Candidate>,
    ) {
        out.clear();
        let n = self.n_items as usize;
        if sc.best.len() != n {
            sc.score = vec![0.0; n];
            sc.hits = vec![0; n];
            sc.best = vec![0.0; n];
            sc.best_features = vec![0; n];
            sc.best_window = vec![(0, 0); n];
        }
        let mut ids = std::mem::take(&mut sc.ids);
        ids.clear();
        ids.extend(
            tokens
                .iter()
                .map(|t| self.vocab.get(t.as_ref()).copied().unwrap_or(0)),
        );
        let w = self.window;
        if ids.len() <= w {
            self.window(&ids, 0, params.min_features, sc);
        } else {
            let mut start = 0;
            while start + w <= ids.len() {
                self.window(&ids[start..start + w], start, params.min_features, sc);
                start += self.stride;
            }
            if start - self.stride != ids.len() - w {
                self.window(
                    &ids[ids.len() - w..],
                    ids.len() - w,
                    params.min_features,
                    sc,
                );
            }
        }
        sc.ids = ids;
        for &item in &sc.seen {
            let i = item as usize;
            if sc.best[i] >= params.threshold {
                out.push(Candidate {
                    item,
                    score: sc.best[i],
                    features: sc.best_features[i],
                    window: sc.best_window[i],
                });
            }
            sc.best[i] = 0.0;
        }
        sc.seen.clear();
        out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.item.cmp(&b.item)));
        out.truncate(params.max_candidates);
    }
}

static LEXICAL_CACHE: Lazy<Mutex<std::collections::HashMap<String, Arc<LexicalIndex>>>> =
    Lazy::new(|| Mutex::new(std::collections::HashMap::new()));

/// Load (once per process and path) a lexical index, checking that it was built
/// with the active normalization config.
pub fn load_lexical_cached(path: &str) -> PyResult<Arc<LexicalIndex>> {
    let key = std::fs::canonicalize(path)
        .unwrap_or_else(|_| Path::new(path).to_path_buf())
        .to_string_lossy()
        .to_string();
    {
        let cache = LEXICAL_CACHE
            .lock()
            .map_err(|_| PyValueError::new_err("Failed to lock lexical cache"))?;
        if let Some(e) = cache.get(&key) {
            return Ok(Arc::clone(e));
        }
    }
    let idx = LexicalIndex::open(path).map_err(PyValueError::new_err)?;
    let active = crate::text::normalization_config_sha_hex();
    if idx.normalization_config_sha != active {
        return Err(PyValueError::new_err(format!(
            "Lexical index '{}' was built with normalization config {}, but the active config is {}. \
             Rebuild it with build-lexical-index under the scan's ngram config.",
            path, idx.normalization_config_sha, active
        )));
    }
    let idx = Arc::new(idx);
    let mut cache = LEXICAL_CACHE
        .lock()
        .map_err(|_| PyValueError::new_err("Failed to lock lexical cache"))?;
    Ok(Arc::clone(cache.entry(key).or_insert(idx)))
}

#[derive(Deserialize)]
struct ItemTextRow {
    item_idx: u32,
    fields: Vec<FieldValue>,
}

/// Build statistics returned to Python.
type BuildStats = (u32, usize, usize, usize, usize, usize);

/// Build `<index>.lexical` from an `.items.text.jsonl` sidecar.
///
/// `extra_meta` is a JSON object (provenance written by the Python wrapper) merged
/// into the file's metadata. Returns `(n_items, uncovered_items, features_seen,
/// features_kept, postings, longest_posting)`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (items_text_path, out_path, max_df=10, max_share=0.2, window=DEFAULT_WINDOW, stride=DEFAULT_STRIDE, pair_reach=DEFAULT_PAIR_REACH, extra_meta="{}"))]
pub fn build_lexical_index_rust(
    py: Python<'_>,
    items_text_path: &str,
    out_path: &str,
    max_df: u32,
    max_share: f64,
    window: usize,
    stride: usize,
    pair_reach: usize,
    extra_meta: &str,
) -> PyResult<BuildStats> {
    if max_df < 1 {
        return Err(PyValueError::new_err("max_df must be >= 1"));
    }
    if !(0.0..=1.0).contains(&max_share) {
        return Err(PyValueError::new_err("max_share must be in [0, 1]"));
    }
    if window == 0 || stride == 0 || stride > window || pair_reach == 0 {
        return Err(PyValueError::new_err(
            "window, stride and pair_reach must be >= 1, with stride <= window",
        ));
    }
    let mut meta: serde_json::Map<String, serde_json::Value> = serde_json::from_str(extra_meta)
        .map_err(|e| PyValueError::new_err(format!("extra_meta is not a JSON object: {}", e)))?;
    let items_text_path = items_text_path.to_string();
    let out_path = out_path.to_string();
    py.detach(move || -> Result<BuildStats, String> {
        let re = get_word_re();
        // Item token ids, in item order.
        let f = File::open(&items_text_path)
            .map_err(|e| format!("Cannot open '{}': {}", items_text_path, e))?;
        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut names: Vec<String> = vec![String::new()];
        let mut is_num: Vec<bool> = vec![false];
        let mut items: Vec<Vec<u32>> = Vec::new();
        for (lineno, line) in BufReader::new(f).lines().enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            let row: ItemTextRow = serde_json::from_str(&line)
                .map_err(|e| format!("{} line {}: {}", items_text_path, lineno + 1, e))?;
            if row.item_idx as usize != items.len() {
                return Err(format!(
                    "{} line {}: item_idx {} out of order (expected {})",
                    items_text_path,
                    lineno + 1,
                    row.item_idx,
                    items.len()
                ));
            }
            // Fields joined by the field separator (dropped from the tokens below),
            // list fields such as MC options joined by spaces.
            let text = row
                .fields
                .iter()
                .map(FieldValue::text)
                .collect::<Vec<_>>()
                .join(FIELD_SEPARATOR);
            let ids: Vec<u32> = normalize_text_rust(&text, re)
                .into_iter()
                .filter(|t| t != FIELD_SEPARATOR)
                .map(|t| {
                    if let Some(&id) = vocab.get(&t) {
                        return id;
                    }
                    let id = names.len() as u32;
                    is_num.push(is_number(&t));
                    vocab.insert(t.clone(), id);
                    names.push(t);
                    id
                })
                .collect();
            items.push(ids);
        }
        let n = items.len();
        if n == 0 {
            return Err(format!("'{}' holds no items", items_text_path));
        }
        if names.len() as u64 > ID_MASK {
            return Err("vocabulary too large for the lexical index".to_string());
        }

        // Distinct features per item and their document frequencies.
        let mut feats: Vec<Vec<u64>> = Vec::with_capacity(n);
        let mut df: HashMap<u64, u32> = HashMap::new();
        let mut buf = Vec::new();
        for ids in &items {
            item_features(ids, &is_num, pair_reach, &mut buf);
            for &k in &buf {
                *df.entry(k).or_insert(0) += 1;
            }
            feats.push(buf.clone());
        }
        drop(items);
        let cutoff = f64::max(2.0, max_share * n as f64);
        let keep = |d: u32| (d as f64) <= cutoff && d <= max_df;
        let weight = |k: u64, d: u32| -> f32 {
            let factor = match k >> 60 {
                KIND_U => FACTOR_U,
                KIND_P => FACTOR_P,
                _ => FACTOR_N,
            };
            (factor * (1.0 + (((n + 1) as f64) / ((d + 1) as f64)).ln())) as f32
        };

        // Kept postings, keyed by the final vocabulary (tokens of kept features only).
        let mut remap: Vec<u32> = vec![0; names.len()];
        let mut final_vocab: Vec<String> = Vec::new();
        let mut map_id = |old: u32| -> u32 {
            if old == 0 {
                return 0;
            }
            if remap[old as usize] == 0 {
                final_vocab.push(names[old as usize].clone());
                remap[old as usize] = final_vocab.len() as u32;
            }
            remap[old as usize]
        };
        let mut entries: Vec<(u64, u32, f32)> = Vec::new();
        let mut uncovered = 0usize;
        for (j, f) in feats.iter().enumerate() {
            let kept: Vec<(u64, f32)> = f
                .iter()
                .filter_map(|&k| {
                    let d = df[&k];
                    keep(d).then(|| (k, weight(k, d)))
                })
                .collect();
            if kept.is_empty() {
                uncovered += 1;
                continue;
            }
            let total: f64 = kept.iter().map(|&(_, w)| w as f64).sum();
            for (k, w) in kept {
                let kind = k >> 60;
                let a = map_id(((k >> ID_BITS) & ID_MASK) as u32);
                let b = map_id((k & ID_MASK) as u32);
                entries.push((key(kind, a, b), j as u32, (w as f64 / total) as f32));
            }
        }
        let features_seen = df.len();
        drop(df);
        drop(feats);
        entries.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));

        let mut keys: Vec<u64> = Vec::new();
        let mut offs: Vec<u64> = Vec::new();
        let mut longest = 0usize;
        let mut run = 0usize;
        for (i, e) in entries.iter().enumerate() {
            if keys.last() != Some(&e.0) {
                keys.push(e.0);
                offs.push(i as u64);
                run = 0;
            }
            run += 1;
            longest = longest.max(run);
        }
        offs.push(entries.len() as u64);

        meta.insert("format_version".into(), LEXICAL_FORMAT_VERSION.into());
        meta.insert("n_items".into(), (n as u64).into());
        meta.insert("window".into(), window.into());
        meta.insert("stride".into(), stride.into());
        meta.insert("pair_reach".into(), pair_reach.into());
        meta.insert("max_df".into(), max_df.into());
        meta.insert("max_share".into(), max_share.into());
        meta.insert(
            "weights".into(),
            serde_json::json!({"u": FACTOR_U, "p": FACTOR_P, "n": FACTOR_N}),
        );
        meta.insert("uncovered_items".into(), uncovered.into());
        meta.insert("features".into(), keys.len().into());
        meta.insert("postings".into(), entries.len().into());
        meta.insert(
            "normalization_config_sha".into(),
            crate::text::normalization_config_sha_hex().into(),
        );
        meta.insert("vocab".into(), final_vocab.into());
        let meta_bytes = serde_json::to_vec(&meta).map_err(|e| e.to_string())?;

        let tmp = format!("{}.tmp", out_path);
        {
            let file = File::create(&tmp).map_err(|e| format!("Cannot create '{}': {}", tmp, e))?;
            let mut w = BufWriter::new(file);
            let io = |e: std::io::Error| e.to_string();
            write_header(&mut w, FileType::LexicalPostings, 0, keys.len() as u64).map_err(io)?;
            w.write_u64::<LittleEndian>(meta_bytes.len() as u64)
                .map_err(io)?;
            w.write_all(&meta_bytes).map_err(io)?;
            for k in &keys {
                w.write_u64::<LittleEndian>(*k).map_err(io)?;
            }
            for o in &offs {
                w.write_u64::<LittleEndian>(*o).map_err(io)?;
            }
            for &(_, item, weight) in &entries {
                w.write_u32::<LittleEndian>(item).map_err(io)?;
                w.write_f32::<LittleEndian>(weight).map_err(io)?;
            }
            w.flush().map_err(io)?;
        }
        std::fs::rename(&tmp, &out_path).map_err(|e| e.to_string())?;
        // A rebuilt file must not be served from a stale cache entry.
        if let Ok(mut cache) = LEXICAL_CACHE.lock() {
            cache.clear();
        }
        Ok((
            n as u32,
            uncovered,
            features_seen,
            keys.len(),
            entries.len(),
            longest,
        ))
    })
    .map_err(PyValueError::new_err)
}

/// Candidate tuples `(item, score, features, window_start, window_end)`.
type CandidateTuple = (u32, f32, u32, u32, u32);

/// Score texts against a lexical index, as the scanner does for each sub-document
/// (each text normalized, then scored). For tests, evaluation and debugging.
#[pyfunction]
#[pyo3(signature = (lexical_path, texts, threshold=0.45, min_features=15, max_candidates=5))]
pub fn lexical_score_texts(
    py: Python<'_>,
    lexical_path: &str,
    texts: Vec<String>,
    threshold: f32,
    min_features: u32,
    max_candidates: usize,
) -> PyResult<Vec<Vec<CandidateTuple>>> {
    let idx = load_lexical_cached(lexical_path)?;
    let params = LexicalParams {
        threshold,
        min_features,
        max_candidates,
    };
    Ok(py.detach(move || {
        let re = get_word_re();
        let mut sc = LexicalScratch::default();
        let mut out = Vec::new();
        texts
            .iter()
            .map(|t| {
                idx.score(&normalize_text_rust(t, re), &params, &mut sc, &mut out);
                out.iter()
                    .map(|c| (c.item, c.score, c.features, c.window.0, c.window.1))
                    .collect()
            })
            .collect()
    }))
}
