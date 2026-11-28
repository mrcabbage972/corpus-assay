"""Does cheap text evidence separate real copies from same-topic lexical candidates?

Usage: python -I evidence_check.py <work dir> <items.text.jsonl> [min_retention]

Pairs, all at the chosen setting (max_df 10, min features 15, score >= 0.45):
- planted positives: planted documents whose lexical candidates include the planted
  item (dev split for fitting, test split for evaluation; items were split at random);
- natural pairs judged by the LLM judge (copy or paraphrase = real; variant, related,
  unrelated = not): the tulu3 dev and test background candidates and the MixtureVitae
  sample. Documents are assigned to fit or eval at random (seeded), per corpus.

Features, from the item text and the excerpt the judge saw: longest common substring
(characters, light-normalized), shared token bigrams and trigrams (share of the
item's), shared numbers (share of the item's), in-order token overlap (longest common
subsequence over the item's tokens), and the lexical score. A rule keeps a pair when a
feature is at or above a cut-off; on the fit half it is the cut-off giving the highest
natural precision that keeps at least min_retention of the planted rewrites (default
0.9). The chosen rules are then reported on the eval half. Aggregates only.
"""

from __future__ import annotations

import glob
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
import judge  # noqa: E402

from corpus_assay._native import (  # noqa: E402
    light_normalize,
    longest_common_substring,
    normalize_text,
)

SETTING = "df10.k15.t0.05"
THRESHOLD = 0.45
REWRITES = ("reword", "restructure", "lmsys_gpt4")
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
SEED = 1306


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def tokens(text: str) -> list[str]:
    return [t for t in normalize_text(text) if t != "<|field_sep|>"]


def ngrams(toks: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def lcs_len(a: list[str], b: list[str]) -> int:
    """Longest common subsequence of two token lists (in-order overlap)."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def features(item: str, excerpt: str, score: float) -> dict[str, float]:
    it, ex = tokens(item), tokens(excerpt)
    li, le = light_normalize(item), light_normalize(excerpt)
    lcs = longest_common_substring(li, le)
    out = {
        "lcs_chars": float(lcs),
        "lcs_ratio": lcs / max(1, len(li)),
        "bigram_share": len(ngrams(it, 2) & ngrams(ex, 2)) / max(1, len(ngrams(it, 2))),
        "trigram_share": len(ngrams(it, 3) & ngrams(ex, 3))
        / max(1, len(ngrams(it, 3))),
        "order_share": lcs_len(it[:200], ex[:600]) / max(1, min(len(it), 200)),
        "score": score,
    }
    nums = set(NUMBER.findall(li))
    out["number_share"] = (
        len(nums & set(NUMBER.findall(le))) / len(nums) if nums else math.nan
    )
    return out


def planted_pairs(base: Path, split: str, texts: dict[int, str]) -> list[dict]:
    meta = [
        json.loads(line)
        for line in open(base / "data" / "eval" / f"{split}_plant_meta.jsonl")
    ]
    docs = (
        pq.read_table(
            base / "data" / "eval" / f"{split}_plant.parquet", columns=["text"]
        )
        .column("text")
        .to_pylist()
    )
    loc, rng = judge.Locator(), random.Random(SEED)
    rows = []
    pattern = str(
        base
        / "results"
        / f"{split}_plant.lex.{SETTING}"
        / "lexical_candidates"
        / "*.ndjson"
    )
    for f in glob.glob(pattern):
        for line in open(f):
            r = json.loads(line)
            m = meta[r["row_index"]]
            for c in r["candidates"]:
                if c["item_id"] == m["item_idx"] and c["score"] >= THRESHOLD:
                    excerpt = loc.excerpt(docs[r["row_index"]], tuple(c["window"]), rng)
                    rows.append(
                        {
                            "variant": m["variant"],
                            "benchmark": m["benchmark"],
                            **features(texts[c["item_id"]], excerpt, c["score"]),
                        }
                    )
    return rows


def natural_pairs(base: Path, texts: dict[int, str]) -> list[dict]:
    """Judged pairs at the chosen setting, with the excerpt the judge saw."""
    labels: dict[str, str] = {}
    for d in ("dev_bg", "test_bg", "mv"):
        for line in open(base / "judge" / d / "labels.jsonl"):
            r = json.loads(line)
            labels[r["key"]] = r["label"]
    excerpts: dict[str, dict] = {}
    for f in ("dev_bg_pairs.jsonl", "test_bg_pairs.jsonl", "test_bg_pairs_df10.jsonl"):
        for line in open(base / "judge" / f):
            p = json.loads(line)
            excerpts.setdefault(p["key"], p)
    for line in open(base / "mv" / "out" / "mv_judge_pairs.jsonl"):
        p = json.loads(line)
        excerpts[p["key"]] = p
    rows = []
    # tulu3: every candidate pair at the chosen setting; all are labeled.
    for split, prefix in (("dev", "dev_bg"), ("test", "test_bg_candidates")):
        pattern = str(
            base
            / "results"
            / f"{split}_bg.lex.{SETTING}"
            / "lexical_candidates"
            / "*.ndjson"
        )
        for f in glob.glob(pattern):
            for line in open(f):
                r = json.loads(line)
                for c in r["candidates"]:
                    if c["score"] < THRESHOLD:
                        continue
                    key = f"{prefix}:{r['row_index']}:{c['item_id']}"
                    if key not in labels or key not in excerpts:
                        raise SystemExit(f"unlabeled pair at the chosen setting: {key}")
                    rows.append(
                        {
                            "corpus": f"tulu3-{split}",
                            "doc": f"{split}:{r['row_index']}",
                            "real": labels[key] in ("copy", "paraphrase"),
                            "label": labels[key],
                            "channels": r["channels"],
                            **features(
                                texts[c["item_id"]],
                                excerpts[key]["excerpt"],
                                c["score"],
                            ),
                        }
                    )
    # MixtureVitae: the random sample of the chosen setting's pairs.
    for key, p in excerpts.items():
        if key.startswith("mv:") and key in labels:
            rows.append(
                {
                    "corpus": "mixturevitae",
                    "doc": key.rsplit(":", 1)[0],
                    "real": labels[key] in ("copy", "paraphrase"),
                    "label": labels[key],
                    "channels": p["channels"],
                    **features(texts[p["item_idx"]], p["excerpt"], p["score"]),
                }
            )
    return rows


FEATURES = [
    "lcs_chars",
    "lcs_ratio",
    "bigram_share",
    "trigram_share",
    "number_share",
    "order_share",
    "score",
]


def auc(pos: list[float], neg: list[float]) -> float:
    pos = [x for x in pos if not math.isnan(x)]
    neg = [x for x in neg if not math.isnan(x)]
    if not pos or not neg:
        return math.nan
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def keep(row: dict, f: str, cut: float) -> bool:
    v = row[f]
    return (not math.isnan(v)) and v >= cut


def main() -> None:
    base, items_path = Path(sys.argv[1]), Path(sys.argv[2])
    min_ret = float(sys.argv[3]) if len(sys.argv) > 3 else 0.9
    texts = judge.item_texts(items_path)
    plant = {
        "fit": planted_pairs(base, "dev", texts),
        "eval": planted_pairs(base, "test", texts),
    }
    natural = natural_pairs(base, texts)
    # Random, seeded, per-corpus assignment of documents to fit / eval.
    rng = random.Random(SEED)
    side: dict[str, str] = {}
    for corpus in sorted({r["corpus"] for r in natural}):
        docs = sorted({r["doc"] for r in natural if r["corpus"] == corpus})
        rng.shuffle(docs)
        for i, d in enumerate(docs):
            side[f"{corpus}|{d}"] = "fit" if i % 2 == 0 else "eval"
    nat = {"fit": [], "eval": []}
    for r in natural:
        nat[side[f"{r['corpus']}|{r['doc']}"]].append(r)

    print("## Composition")
    for half in ("fit", "eval"):
        pv = Counter(r["variant"] for r in plant[half])
        nv = Counter((r["corpus"], r["real"]) for r in nat[half])
        print(f"  {half}: planted found {dict(pv)}")
        print(f"        natural pairs (corpus, real): {dict(sorted(nv.items()))}")

    print("\n## AUC, planted rewrites vs natural not-real pairs (fit half; eval half)")
    for f in FEATURES:
        cells = []
        for half in ("fit", "eval"):
            pos = [r[f] for r in plant[half] if r["variant"] in REWRITES]
            for corpus in ("tulu3", "mixturevitae"):
                neg = [
                    r[f]
                    for r in nat[half]
                    if not r["real"] and r["corpus"].startswith(corpus)
                ]
                cells.append(f"{auc(pos, neg):.2f}")
        print(
            f"  {f:14} tulu3 {cells[0]} / {cells[2]}   mixturevitae {cells[1]} / {cells[3]}"
        )

    def evaluate(half: str, f: str, cut: float) -> dict:
        out = {}
        for v in ("verbatim", *REWRITES):
            rows = [r for r in plant[half] if r["variant"] == v]
            out[v] = sum(keep(r, f, cut) for r in rows) / max(1, len(rows))
        rw = [r for r in plant[half] if r["variant"] in REWRITES]
        out["rewrites"] = sum(keep(r, f, cut) for r in rw) / max(1, len(rw))
        for corpus in ("tulu3", "mixturevitae"):
            rows = [r for r in nat[half] if r["corpus"].startswith(corpus)]
            kept = [r for r in rows if keep(r, f, cut)]
            real = [r for r in rows if r["real"]]
            out[f"{corpus}_n"] = len(rows)
            out[f"{corpus}_prec_before"] = sum(r["real"] for r in rows) / max(
                1, len(rows)
            )
            out[f"{corpus}_kept"] = len(kept)
            out[f"{corpus}_prec_after"] = (
                sum(r["real"] for r in kept) / len(kept) if kept else math.nan
            )
            out[f"{corpus}_real_kept"] = (sum(r["real"] for r in kept), len(real))
        return out

    print(
        f"\n## Rules chosen on the fit half (keep >= {min_ret:.0%} of planted rewrites), reported on eval"
    )
    chosen = []
    for f in FEATURES:
        vals = sorted(
            {round(r[f], 3) for r in plant["fit"] + nat["fit"] if not math.isnan(r[f])}
        )
        best = None
        for cut in vals:
            e = evaluate("fit", f, cut)
            if e["rewrites"] < min_ret:
                break
            kept = [r for r in nat["fit"] if keep(r, f, cut)]
            prec = sum(r["real"] for r in kept) / len(kept) if kept else 0.0
            if best is None or prec > best[1]:
                best = (cut, prec)
        if best:
            chosen.append((f, best[0]))
    print(
        f"  {'rule':24} {'rewrites kept':>13} {'verbatim':>8} | {'tulu3 prec':>18} {'real kept':>9} | {'MV prec':>16} {'MV kept':>9}"
    )
    e0 = evaluate("eval", "score", THRESHOLD)
    print(
        f"  {'none (all candidates)':24} {e0['rewrites']:13.1%} {e0['verbatim']:8.1%} | "
        f"{e0['tulu3_prec_before']:8.1%} (n={e0['tulu3_n']:3}) {'':>9} | {e0['mixturevitae_prec_before']:6.1%} (n={e0['mixturevitae_n']:3}) {'':>9}"
    )
    for f, cut in chosen:
        e = evaluate("eval", f, cut)
        tk, tr = e["tulu3_real_kept"]
        mk, mr = e["mixturevitae_real_kept"]
        lo, hi = wilson(
            round(e["tulu3_prec_after"] * e["tulu3_kept"]) if e["tulu3_kept"] else 0,
            e["tulu3_kept"],
        )
        print(
            f"  {f + ' >= ' + format(cut, '.3g'):24} {e['rewrites']:13.1%} {e['verbatim']:8.1%} | "
            f"{e['tulu3_prec_after']:6.1%} of {e['tulu3_kept']:3} [{lo:.0%},{hi:.0%}] {tk:3}/{tr:<3}   | "
            f"{e['mixturevitae_prec_after']:6.1%} of {e['mixturevitae_kept']:3} {mk:3}/{mr:<3}"
        )
        print(
            f"  {'':24} by variant kept: "
            + ", ".join(f"{v} {e[v]:.0%}" for v in REWRITES)
        )

    print(
        "\n## tulu3 eval pairs in documents no other channel flagged (what the channel adds)"
    )
    only = [
        r for r in nat["eval"] if r["corpus"].startswith("tulu3") and not r["channels"]
    ]
    real = sum(r["real"] for r in only)
    print(
        f"  all candidates: {real}/{len(only)} real ({real / max(1, len(only)):.1%}); labels {dict(Counter(r['label'] for r in only))}"
    )
    for f, cut in chosen:
        kept = [r for r in only if keep(r, f, cut)]
        k = sum(r["real"] for r in kept)
        lo, hi = wilson(k, len(kept))
        print(
            f"  {f + ' >= ' + format(cut, '.3g'):24} {k}/{len(kept)} real ({k / max(1, len(kept)):.1%} [{lo:.0%},{hi:.0%}]); real kept {k}/{real}"
        )

    print("\n## Natural not-real pairs by label, median feature (eval half)")
    by = defaultdict(list)
    for r in nat["eval"]:
        by[(r["corpus"].split("-")[0], r["label"])].append(r)
    for (corpus, label), rows in sorted(by.items()):
        med = {
            f: sorted(r[f] for r in rows if not math.isnan(r[f]))[len(rows) // 2]
            if rows
            else math.nan
            for f in ("lcs_chars", "bigram_share", "order_share")
        }
        print(
            f"  {corpus:12} {label:10} n={len(rows):3} "
            + " ".join(f"{k} {v:.2f}" for k, v in med.items())
        )
    rw = [r for r in plant["eval"] if r["variant"] in REWRITES]
    med = {
        f: sorted(r[f] for r in rw)[len(rw) // 2]
        for f in ("lcs_chars", "bigram_share", "order_share")
    }
    print(
        f"  {'planted':12} {'rewrites':10} n={len(rw):3} "
        + " ".join(f"{k} {v:.2f}" for k, v in med.items())
    )


if __name__ == "__main__":
    main()
