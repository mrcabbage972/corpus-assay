"""The lexical candidate channel (experimental, report-only).

A reference implementation in pure Python, written from the method's description
and independent of ``src/lexical.rs``, builds the postings and scores documents;
the Rust build and scorer must agree with it. The scan tests check the candidate
records, that the channel never changes which documents are flagged, that a shard
scanned in row-group ranges gives the same candidates as a whole scan, and the
checks that keep a sidecar from being used with the wrong index.
"""

from __future__ import annotations

import io
import itertools
import json
import math
import random
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from corpus_assay import formats
from corpus_assay._native import (
    build_lexical_index_rust,
    lexical_score_texts,
    light_normalize,
    longest_common_substring,
    normalize_text,
    scan_stream_rust,
)
from corpus_assay.benchmark_spec import BenchmarkSpec
from corpus_assay.benchmarks import _field_values
from corpus_assay.config import ScanConfig
from corpus_assay.indexing import build_index, write_native_index_artifacts
from corpus_assay.lexical import (
    LEXICAL_RECORD_SCHEMA_VERSION,
    build_lexical_index,
    check_lexical_compatibility,
    lexical_index_path,
    read_lexical_meta,
)
from corpus_assay.scanner.fingerprint import build_run_fingerprint
from corpus_assay.scanner.io import write_run_outputs
from corpus_assay.scanner.layout import OutputLayout
from corpus_assay.scanner.runner import do_scan

FIELD_SEP = "<|field_sep|>"
WINDOW, STRIDE, REACH = 64, 32, 6
FACTOR = {"u": 1.0, "p": 0.2, "n": 2.0}
NGRAM = 13

# ---------------------------------------------------------------------------
# Reference implementation
# ---------------------------------------------------------------------------


def ref_item_tokens(fields: list[Any]) -> list[str]:
    text = FIELD_SEP.join(" ".join(f) if isinstance(f, list) else f for f in fields)
    return [t for t in normalize_text(text) if t != FIELD_SEP]


def ref_features(tokens: list[str]) -> set[tuple[str, ...]]:
    feats: set[tuple[str, ...]] = {("u", t) for t in tokens}
    nums = sorted({t for t in tokens if t.isascii() and t.isdigit()})
    feats |= {("n", a, b) for a, b in itertools.combinations(nums, 2)}
    for i, a in enumerate(tokens):
        for b in tokens[i + 1 : i + 1 + REACH]:
            if b != a:
                feats.add(("p", *sorted((a, b))))
    return feats


def ref_build(
    items: list[list[Any]], max_df: int, max_share: float
) -> tuple[dict[tuple[str, ...], dict[int, float]], int]:
    sets = [ref_features(ref_item_tokens(fields)) for fields in items]
    n = len(sets)
    df = Counter(f for s in sets for f in s)
    cutoff = max(2.0, max_share * n)
    postings: dict[tuple[str, ...], dict[int, float]] = defaultdict(dict)
    uncovered = 0
    for j, s in enumerate(sets):
        kept = {
            f: float(np.float32(FACTOR[f[0]] * (1 + math.log((n + 1) / (df[f] + 1)))))
            for f in s
            if df[f] <= cutoff and df[f] <= max_df
        }
        if not kept:
            uncovered += 1
            continue
        total = sum(kept.values())
        for f, w in kept.items():
            postings[f][j] = float(np.float32(w / total))
    return dict(postings), uncovered


def ref_score(
    postings: dict[tuple[str, ...], dict[int, float]],
    text: str,
    threshold: float,
    min_features: int,
    max_candidates: int = 5,
) -> list[tuple[int, float, int]]:
    vocab = {t for f in postings for t in f[1:]}
    toks = [t if t in vocab else None for t in normalize_text(text)]
    if len(toks) <= WINDOW:
        starts = [0]
    else:
        starts = list(range(0, len(toks) - WINDOW + 1, STRIDE))
        if starts[-1] != len(toks) - WINDOW:
            starts.append(len(toks) - WINDOW)
    best: dict[int, tuple[float, int]] = {}
    for start in starts:
        w = toks[start : start + WINDOW]
        words = {t for t in w if t is not None}
        feats: set[tuple[str, ...]] = {("u", t) for t in words}
        nums = sorted(t for t in words if t.isdigit())
        feats |= {("n", a, b) for a, b in itertools.combinations(nums, 2)}
        for i, a in enumerate(w):
            if a is None:
                continue
            for b in w[i + 1 : i + 1 + REACH]:
                if b is not None and b != a:
                    feats.add(("p", *sorted((a, b))))
        score: dict[int, float] = defaultdict(float)
        hits: Counter[int] = Counter()
        for f in feats:
            for item, wt in postings.get(f, {}).items():
                score[item] += wt
                hits[item] += 1
        for item, s in score.items():
            if hits[item] >= min_features and s > best.get(item, (0.0, 0))[0]:
                best[item] = (s, hits[item])
    out = [(i, s, h) for i, (s, h) in best.items() if s >= threshold]
    out.sort(key=lambda c: (-c[1], c[0]))
    return out[:max_candidates]


def read_lexical(path: Path) -> dict[tuple[str, ...], dict[int, float]]:
    """Decode a .lexical file into {feature: {item: weight}}."""
    with path.open("rb") as f:
        header = formats.read_header(f)
        assert header.file_type == formats.FileType.LEXICAL_POSTINGS
        (meta_len,) = struct.unpack("<Q", f.read(8))
        meta = json.loads(f.read(meta_len))
        k = header.record_count
        keys = struct.unpack(f"<{k}Q", f.read(8 * k))
        offs = struct.unpack(f"<{k + 1}Q", f.read(8 * (k + 1)))
        raw = f.read()
    entries = [struct.unpack_from("<If", raw, 8 * i) for i in range(offs[-1])]
    vocab = ["", *meta["vocab"]]
    kind_name = {1: "u", 2: "n", 3: "p"}
    out: dict[tuple[str, ...], dict[int, float]] = {}
    for key, start, end in zip(keys, offs, offs[1:]):
        kind = kind_name[key >> 60]
        a, b = (key >> 30) & ((1 << 30) - 1), key & ((1 << 30) - 1)
        feat = ("u", vocab[a]) if kind == "u" else (kind, *sorted((vocab[a], vocab[b])))
        out[feat] = {item: w for item, w in entries[start:end]}
    return out


# ---------------------------------------------------------------------------
# Synthetic items
# ---------------------------------------------------------------------------

WORDS = [f"w{i}" for i in range(400)]  # w-tokens: never stop words


def _synthetic_items(rng: random.Random, n: int) -> list[list[Any]]:
    common = WORDS[:5]  # in every item: dropped by the df cap
    items = []
    for _ in range(n):
        q = rng.sample(WORDS[5:], rng.randint(8, 30)) + common
        rng.shuffle(q)
        nums = [str(rng.randint(1, 99)) for _ in range(rng.randint(0, 3))]
        choices = [" ".join(rng.sample(WORDS[5:], 3)) for _ in range(rng.randint(0, 4))]
        items.append([" ".join(q + nums), choices] if choices else [" ".join(q + nums)])
    return items


def _write_items_text(path: Path, items: list[list[Any]]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for i, fields in enumerate(items):
            f.write(
                json.dumps(
                    {
                        "item_idx": i,
                        "benchmark": "S",
                        "item_id": f"S#{i}",
                        "fields": fields,
                    }
                )
                + "\n"
            )
    return path


def _doc_from(rng: random.Random, fields: list[Any], keep: float) -> str:
    toks = ref_item_tokens(fields)
    kept = [t for t in toks if rng.random() < keep]
    filler = rng.sample(WORDS[5:], 6)
    return " ".join(filler + kept + filler)


# ---------------------------------------------------------------------------
# Build and scorer vs the reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_df,max_share", [(20, 0.2), (3, 1.0), (1000, 0.05)])
def test_build_matches_reference(tmp_path: Path, max_df: int, max_share: float) -> None:
    rng = random.Random(7)
    items = _synthetic_items(rng, 60)
    text = _write_items_text(tmp_path / "s.native.items.text.jsonl", items)
    out = tmp_path / "s.lexical"
    n_items, uncovered, _, kept, n_postings, longest = build_lexical_index_rust(
        str(text), str(out), max_df=max_df, max_share=max_share
    )
    ref, ref_uncovered = ref_build(items, max_df, max_share)
    got = read_lexical(out)
    assert n_items == 60 and uncovered == ref_uncovered
    assert got.keys() == ref.keys() and kept == len(ref)
    assert n_postings == sum(len(v) for v in ref.values())
    assert longest == max(len(v) for v in ref.values())
    for feat, posts in ref.items():
        assert got[feat].keys() == posts.keys(), feat
        for item, w in posts.items():
            assert got[feat][item] == pytest.approx(w, rel=1e-6), feat
    # The common words are held by every item: never kept.
    assert not any(f[0] == "u" and f[1] in WORDS[:5] for f in got)


def test_scores_match_reference(tmp_path: Path) -> None:
    rng = random.Random(11)
    items = _synthetic_items(rng, 80)
    text = _write_items_text(tmp_path / "s.native.items.text.jsonl", items)
    out = tmp_path / "s.lexical"
    build_lexical_index_rust(str(text), str(out), max_df=20, max_share=0.2)
    ref, _ = ref_build(items, 20, 0.2)
    docs = [
        _doc_from(rng, items[i], keep)
        for i in range(0, 80, 3)
        for keep in (1.0, 0.7, 0.4)
    ]
    docs += [
        " ".join(rng.choices(WORDS, k=200)) for _ in range(10)
    ]  # long, many windows
    for threshold, min_features in [(0.3, 1), (0.5, 5), (0.2, 12)]:
        got = lexical_score_texts(str(out), docs, threshold, min_features, 5)
        n_cands = 0
        for doc, cands in zip(docs, got):
            want = ref_score(ref, doc, threshold, min_features)
            # Scores are summed in f32 (Rust) and f64 (reference): ignore ties at
            # the threshold and at the max_candidates cut.
            assert [c[0] for c in cands] == [c[0] for c in want], doc[:60]
            for (item, score, feats, s, e), (_, rscore, rfeats) in zip(cands, want):
                assert score == pytest.approx(rscore, abs=1e-5)
                assert feats == rfeats and 0 <= s < e
            n_cands += len(cands)
        assert n_cands > 0


def test_features_must_share_one_window(tmp_path: Path) -> None:
    item = " ".join(WORDS[100:130])
    other = " ".join(WORDS[200:230])
    text = _write_items_text(tmp_path / "s.native.items.text.jsonl", [[item], [other]])
    out = tmp_path / "s.lexical"
    build_lexical_index_rust(str(text), str(out))
    filler = " ".join(WORDS[300:380])  # 80 unrelated tokens: more than a window
    together = f"{filler} {item} {filler}"
    spread = (
        " ".join(f"{w} {filler}" for w in item.split()[:15])
        + " "
        + " ".join(f"{w} {filler}" for w in item.split()[15:])
    )
    got = lexical_score_texts(str(out), [together, spread, filler], 0.3, 10)
    assert [c[0] for c in got[0]] == [0]
    item_id, score, feats, start, end = got[0][0]
    assert score == pytest.approx(1.0, abs=1e-5) and end - start == WINDOW
    assert got[1] == [] and got[2] == []
    # Fewer distinct matches than min_features: no candidate, whatever the score.
    assert lexical_score_texts(str(out), [together], 0.3, 10_000)[0] == []


def test_item_with_only_common_words_is_uncovered(tmp_path: Path) -> None:
    items = [[" ".join(WORDS[:5])] for _ in range(4)] + [[" ".join(WORDS[50:70])]]
    text = _write_items_text(tmp_path / "s.native.items.text.jsonl", items)
    stats = build_lexical_index_rust(str(text), str(tmp_path / "s.lexical"), max_df=2)
    assert stats[1] == 4


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------

ITEM = {
    "question": (
        "A cyclist accelerates uniformly from rest and reaches eighteen metres per "
        "second after twelve seconds on a level road beside the canal towpath. "
        "Compute the displacement covered during that interval in metres."
    ),
    "choices": ["108", "216", "54", "162"],
}
OTHER = {
    "question": (
        "Photosynthesis in chloroplasts converts sunlight, carbon dioxide and water "
        "into glucose and oxygen; which pigment absorbs most of the red light?"
    ),
    "choices": ["chlorophyll", "carotene", "xanthophyll", "anthocyanin"],
}
VERBATIM = "Homework help: " + ITEM["question"] + " Options: 108, 216, 54, 162."
# Reworded: the same rare words in another order, a few changed; no 13-gram in common.
REWORDED = (
    "Starting from rest on a level canal towpath road, a cyclist speeds up uniformly; "
    "after twelve seconds the cyclist reaches eighteen metres per second. In metres, "
    "what displacement is covered over that interval? 108 / 216 / 54 / 162"
)
UNRELATED = (
    "The harbour weather report mentions gentle breezes over the marina, a calm "
    "evening tide, and fishing boats returning before sunset."
)


class _Loader:
    dataset_fingerprints: list = []

    def __init__(self, spec: BenchmarkSpec, rows: list[dict]) -> None:
        self.spec, self.rows = spec, rows

    def load_positive_fields(self):
        for row in self.rows:
            yield _field_values(row, self.spec.fields)

    def load_negative(self):
        return iter(())


@pytest.fixture
def index(tmp_path: Path) -> str:
    spec = BenchmarkSpec(name="MC", dataset="x", fields=["question", "choices"])
    result = build_index(
        benchmarks=[spec],
        ngram=NGRAM,
        loader_factory=lambda s: _Loader(s, [ITEM, OTHER]),  # type: ignore[arg-type,return-value]
    )
    path = tmp_path / "mc.native"
    write_native_index_artifacts(result, str(path))
    return str(path)


@pytest.fixture
def lexical(index: str) -> str:
    path, stats = build_lexical_index(index)
    assert path == lexical_index_path(index) and stats.n_items == 2
    return str(path)


def _scan(index: str, texts: list[str], tmp_path: Path, **kwargs: Any):
    buffer = io.BytesIO()
    pq.write_table(
        pa.table({"text": texts, "id": [f"d{i}" for i in range(len(texts))]}), buffer
    )
    buffer.seek(0)
    counts: dict[str, int] = {}
    out = tmp_path / "lex.ndjson"
    out.unlink(missing_ok=True)
    _, contaminated, records, _ = scan_stream_rust(
        input=buffer,
        text_key="text",
        id_key="id",
        index_path=index,
        n=NGRAM,
        min_hits=3,
        min_coverage=0.001,
        max_return_records=None,
        out_lexical_path=str(out) if kwargs.get("lexical_path") else None,
        lexical_counts=counts,
        **kwargs,
    )
    lexical = (
        [json.loads(line) for line in out.read_text().splitlines()]
        if out.exists()
        else []
    )
    return contaminated, sorted(records), lexical, counts


def test_scan_lists_reworded_copies_without_flagging_them(
    index: str, lexical: str, tmp_path: Path
) -> None:
    texts = [VERBATIM, REWORDED, UNRELATED]
    plain = _scan(index, texts, tmp_path)
    contaminated, records, lex, counts = _scan(
        index,
        texts,
        tmp_path,
        lexical_path=lexical,
        lexical_min_features=5,
        lexical_min_lcs=0,
    )
    # Report-only: the same flags and records with the channel on or off.
    assert (contaminated, records) == plain[:2]
    assert contaminated == 1
    by_doc = {r["doc_id"]: r for r in lex}
    assert set(by_doc) == {"d0-part-0", "d1-part-0"}
    assert by_doc["d0-part-0"]["channels"] == ["ngram"]
    assert by_doc["d1-part-0"]["channels"] == []  # the n-gram channel misses it
    for doc, row in (("d0-part-0", 0), ("d1-part-0", 1)):
        rec = by_doc[doc]
        assert rec["schema_version"] == LEXICAL_RECORD_SCHEMA_VERSION
        assert rec["row_index"] == row and rec["field"] == "text" and rec["part"] == 0
        assert [c["item_id"] for c in rec["candidates"]] == [0]
        cand = rec["candidates"][0]
        assert 0.45 <= cand["score"] <= 1.0 and cand["features"] >= 5
    assert counts == {"docs": 2, "candidates": 2}
    # Off: no counts, no file.
    assert plain[3] == {} and plain[2] == []
    # Shared-run evidence: the verbatim copy holds the whole question as one run,
    # the reworded copy only short ones.
    question = len(light_normalize(ITEM["question"]))
    verbatim_lcs = by_doc["d0-part-0"]["candidates"][0]["lcs_chars"]
    reworded_lcs = by_doc["d1-part-0"]["candidates"][0]["lcs_chars"]
    assert verbatim_lcs >= question
    assert 0 < reworded_lcs < 60
    assert reworded_lcs == longest_common_substring(
        " ".join([ITEM["question"], *ITEM["choices"]]), REWORDED
    )


def test_min_lcs_drops_candidates_without_a_shared_run(
    index: str, lexical: str, tmp_path: Path
) -> None:
    texts = [VERBATIM, REWORDED, UNRELATED]
    plain = _scan(index, texts, tmp_path)
    contaminated, records, lex, counts = _scan(
        index,
        texts,
        tmp_path,
        lexical_path=lexical,
        lexical_min_features=5,
        lexical_min_lcs=60,
    )
    assert (contaminated, records) == plain[:2]  # still report-only
    assert [r["doc_id"] for r in lex] == ["d0-part-0"]
    assert counts == {"docs": 1, "candidates": 1}
    *_, none, counts = _scan(
        index,
        texts,
        tmp_path,
        lexical_path=lexical,
        lexical_min_features=5,
        lexical_min_lcs=100_000,
    )
    assert none == [] and counts == {"docs": 0, "candidates": 0}


def test_lexical_thresholds_are_validated(
    index: str, lexical: str, tmp_path: Path
) -> None:
    for bad in (
        {"lexical_threshold": 0.0},
        {"lexical_threshold": 1.5},
        {"lexical_min_features": 0},
    ):
        with pytest.raises(ValueError, match="lexical"):
            _scan(index, [UNRELATED], tmp_path, lexical_path=lexical, **bad)


def _cfg(
    index: str, shard: Path, out: Path, lexical: str | None, **kw: Any
) -> ScanConfig:
    return ScanConfig(
        inputs=[str(shard)],
        id_key="id",
        index_path=index,
        out_dir=str(out),
        ngram=NGRAM,
        min_hits=3,
        min_coverage=0.001,
        workers=2,
        lexical_path=lexical,
        lexical_min_features=5,
        lexical_min_lcs=0,
        **kw,
    )


def test_split_shard_gives_the_same_candidates(
    index: str, lexical: str, tmp_path: Path
) -> None:
    texts = [UNRELATED, REWORDED, VERBATIM] * 12
    shard = tmp_path / "shard.parquet"
    pq.write_table(
        pa.table({"text": texts, "id": [f"r{i}" for i in range(len(texts))]}),
        shard,
        row_group_size=4,
    )
    whole = _cfg(index, shard, tmp_path / "whole", lexical, rows_per_task=0)
    split = _cfg(index, shard, tmp_path / "split", lexical, rows_per_task=8)
    run_w = do_scan(whole, print_progress=False)
    run_s = do_scan(split, print_progress=False)
    files = []
    for cfg in (whole, split):
        layout = OutputLayout(Path(cfg.out_dir))
        files.append(layout.lexical_candidates_path("shard").read_bytes())
    assert files[0] == files[1] and files[0].count(b"\n") == 24
    assert (
        run_w.total_lexical_candidate_docs == run_s.total_lexical_candidate_docs == 24
    )
    write_run_outputs(OutputLayout(tmp_path / "split"), run_s, split)
    summary = json.loads(
        (tmp_path / "split" / "summaries" / "shard.summary.json").read_text()
    )
    assert (
        summary["lexical_candidate_docs"] == 24 and summary["lexical_candidates"] == 24
    )
    final = json.loads((tmp_path / "split" / "_FINAL_SUMMARY.json").read_text())
    assert final["total_lexical_candidate_docs"] == 24
    manifest = json.loads((tmp_path / "split" / "_RUN_MANIFEST.json").read_text())
    assert manifest["outputs"]["lexical_candidates"] == "lexical_candidates"


def test_channel_off_writes_no_lexical_outputs(index: str, tmp_path: Path) -> None:
    shard = tmp_path / "shard.parquet"
    pq.write_table(pa.table({"text": [REWORDED], "id": ["r0"]}), shard)
    cfg = _cfg(index, shard, tmp_path / "out", None)
    run = do_scan(cfg, print_progress=False)
    assert run.total_lexical_candidate_docs is None
    assert not (tmp_path / "out" / "lexical_candidates").exists()
    summary = json.loads(
        (tmp_path / "out" / "summaries" / "shard.summary.json").read_text()
    )
    assert summary["lexical_candidate_docs"] is None


def test_fingerprint_names_the_lexical_sidecar(
    index: str, lexical: str, tmp_path: Path
) -> None:
    shard = tmp_path / "s.parquet"
    a = build_run_fingerprint(_cfg(index, shard, tmp_path / "o", lexical))
    assert a["lexical_sha256"] and "lexical_sha256" not in build_run_fingerprint(
        _cfg(index, shard, tmp_path / "o", None)
    )
    with open(lexical, "ab") as f:
        f.write(b"\0")
    assert build_run_fingerprint(_cfg(index, shard, tmp_path / "o", lexical)) != a


def test_sidecar_from_other_items_is_refused(
    index: str, lexical: str, tmp_path: Path
) -> None:
    check_lexical_compatibility(index, lexical)
    meta = read_lexical_meta(lexical)
    assert meta["n_items"] == 2 and meta["max_df"] == 10 and "vocab" not in meta
    other = _write_items_text(
        tmp_path / "o.native.items.text.jsonl", [[ITEM["question"]]]
    )
    other_lexical = tmp_path / "o.lexical"
    build_lexical_index_rust(str(other), str(other_lexical))
    with pytest.raises(ValueError, match="different item text"):
        check_lexical_compatibility(index, other_lexical)
    with pytest.raises(ValueError, match="not found"):
        check_lexical_compatibility(index, tmp_path / "missing.lexical")


def _rewrite_meta(path: Path, out: Path, **changes: Any) -> None:
    with path.open("rb") as f:
        head = f.read(formats.HEADER_SIZE)
        (meta_len,) = struct.unpack("<Q", f.read(8))
        meta = json.loads(f.read(meta_len))
        rest = f.read()
    meta.update(changes)
    blob = json.dumps(meta).encode()
    out.write_bytes(head + struct.pack("<Q", len(blob)) + blob + rest)


def test_sidecar_from_another_normalization_or_version_is_refused(
    lexical: str, tmp_path: Path
) -> None:
    wrong_norm = tmp_path / "norm.lexical"
    _rewrite_meta(Path(lexical), wrong_norm, normalization_config_sha="0" * 64)
    with pytest.raises(ValueError, match="normalization config"):
        lexical_score_texts(str(wrong_norm), [REWORDED])
    wrong_version = tmp_path / "version.lexical"
    _rewrite_meta(Path(lexical), wrong_version, format_version=99)
    with pytest.raises(ValueError, match="format version"):
        lexical_score_texts(str(wrong_version), [REWORDED])
    truncated = tmp_path / "short.lexical"
    truncated.write_bytes(Path(lexical).read_bytes()[:-3])
    with pytest.raises(ValueError):
        lexical_score_texts(str(truncated), [REWORDED])
    not_lexical = tmp_path / "x.lexical"
    not_lexical.write_bytes(b"hello world, not an index")
    with pytest.raises(ValueError, match="not a lexical index"):
        lexical_score_texts(str(not_lexical), [REWORDED])
