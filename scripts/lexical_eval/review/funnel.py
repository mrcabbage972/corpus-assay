"""Where known positives drop out of the frozen lexical pipeline (iteration 1 defaults).

Usage: python -I funnel.py <lexeval dir> <unpruned .lexical> <out.json>

Stages, in pipeline order, for each positive (document, item) pair:
  shares_feature  the document shares >= 1 retained (df-capped) feature with the item
  min_features    some 64-token window matches >= 15 of the item's features
  threshold       best window score >= 0.45
  top5            the item ranks in the document's top 5 candidates
  lcs19           the item's text shares a run of >= 19 characters with the document
Counterfactuals:
  lcs_first       LCS filter applied before the top-5 cap (cap over passing candidates)
  unpruned        same scorer and thresholds, index without the df cap (max_df, max_share)
Positives: every tulu3 test plant (by form, all and missed by n-gram+exact) and the
CodeAlpaca pairs the judge labeled copy or paraphrase.
"""

from __future__ import annotations

import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from corpus_assay._native import (
    lexical_score_texts,
    light_normalize,
    longest_common_substring,
)

base, unpruned, out_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
PRUNED = str(base / "idx" / "E.native.lexical.df10")
ITEMS = base / "vm_bundle2" / "idx" / "E.native.items.text.jsonl"
THR, MINF, K, CUT = 0.45, 15, 5, 19
BIG = 10**6
STAGES = ["shares_feature", "min_features", "threshold", "top5", "lcs19"]


def item_whole(fields: list) -> str:
    """As src/exact.rs ItemText + item_text_lcs: the light question, then every other
    field part (light, empty ones dropped), joined by single spaces."""
    if not fields:
        return ""
    first = fields[0]
    whole = light_normalize(" ".join(first) if isinstance(first, list) else first)
    for f in fields[1:]:
        for part in f if isinstance(f, list) else [f]:
            part = light_normalize(part)
            if part:
                whole = f"{whole} {part}" if whole else part
    return whole


items = {}
for line in open(ITEMS):
    r = json.loads(line)
    items[r["item_idx"]] = item_whole(r["fields"])


def flagged(out: Path, key: str) -> dict[int, set[int]]:
    rows: dict[int, set[int]] = defaultdict(set)
    for f in glob.glob(str(out / "contaminated_docs" / "*.ndjson")):
        for line in open(f):
            r = json.loads(line)
            rows[r["row_index"]] |= {h["item_id"] for h in r.get(key) or []}
    return rows


def funnel(pairs: list[tuple[str, int]], batch: int = 100) -> list[dict]:
    """pairs: (document text, target item) -> per-pair stage results."""
    res = []
    for b in range(0, len(pairs), batch):
        chunk = pairs[b : b + batch]
        texts = [t for t, _ in chunk]
        any_f = lexical_score_texts(PRUNED, texts, 1e-9, 1, BIG)
        min_f = lexical_score_texts(PRUNED, texts, 1e-9, MINF, BIG)
        thr = lexical_score_texts(PRUNED, texts, THR, MINF, BIG)
        unp = lexical_score_texts(unpruned, texts, THR, MINF, BIG)
        for (text, item), a, m, t, u in zip(chunk, any_f, min_f, thr, unp):
            light = light_normalize(text)
            target = next((c for c in a if c[0] == item), None)
            ranks = [c[0] for c in t]
            lcs = {
                c[0]: longest_common_substring(items.get(c[0], ""), light) for c in t
            }
            lcs_target = longest_common_substring(items.get(item, ""), light)
            passing = [i for i in ranks if lcs[i] >= CUT]
            row = {
                "item": item,
                "best_features_any": target[2] if target else 0,
                "best_score_any": round(target[1], 4) if target else 0.0,
                "n_candidates_over_threshold": len(ranks),
                "lcs_target": lcs_target,
                "shares_feature": target is not None,
                "min_features": any(c[0] == item for c in m),
                "threshold": item in ranks,
                "top5": item in ranks[:K],
                "lcs19": item in ranks[:K] and lcs_target >= CUT,
                "lcs_first": item in passing[:K],
                "unpruned": any(c[0] == item for c in u) and lcs_target >= CUT,
                "unpruned_score_only": any(c[0] == item for c in u),
            }
            res.append(row)
        print(f"  {b + len(chunk)}/{len(pairs)}", file=sys.stderr, flush=True)
    return res


def first_loss(r: dict) -> str:
    return next((s for s in STAGES if not r[s]), "found")


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "n": n,
        "first_loss": dict(Counter(first_loss(r) for r in rows)),
        "found": sum(r["lcs19"] for r in rows),
        "found_lcs_first": sum(r["lcs_first"] for r in rows),
        "found_unpruned": sum(r["unpruned"] for r in rows),
        "found_unpruned_score_only": sum(r["unpruned_score_only"] for r in rows),
        "median_best_score_any": sorted(r["best_score_any"] for r in rows)[n // 2]
        if n
        else None,
    }


report: dict = {}

# tulu3 test plants
meta = [json.loads(line) for line in open(base / "data/eval/test_plant_meta.jsonl")]
plant = pq.read_table(base / "data/eval/test_plant.parquet", columns=["id", "text"])
text_by_id = dict(zip(plant.column("id").to_pylist(), plant.column("text").to_pylist()))
ids = plant.column("id").to_pylist()
row_of = {i: r for r, i in enumerate(ids)}
ng = flagged(base / "results/test_plant.ngram", "item_hits")
ex = flagged(base / "results/test_plant.exact", "exact_hits")
pairs = [(text_by_id[m["id"]], m["item_idx"]) for m in meta]
rows = funnel(pairs)
for m, r in zip(meta, rows):
    row = row_of[m["id"]]
    r["variant"] = m["variant"]
    r["missed"] = m["item_idx"] not in ng.get(row, set()) | ex.get(row, set())
by = defaultdict(list)
for r in rows:
    by[r["variant"]].append(r)
    if r["missed"]:
        by["missed_by_ngram_exact"].append(r)
report["tulu3_test_plants"] = {k: summarize(v) for k, v in by.items()}

# CodeAlpaca: judge-confirmed copy/paraphrase pairs
ca = (
    pq.read_table(base / "codealpaca/codealpaca.parquet", columns=["text"])
    .column("text")
    .to_pylist()
)
labels = {
    json.loads(line)["key"]: json.loads(line)["label"]
    for line in open(base / "judge/codealpaca/labels.jsonl")
}
cpairs = [json.loads(line) for line in open(base / "codealpaca/judge_pairs.jsonl")]
pos = [p for p in cpairs if labels.get(p["key"]) in ("copy", "paraphrase")]
crow = funnel([(ca[p["row"]], p["item_idx"]) for p in pos], batch=20)
report["codealpaca_confirmed"] = summarize(crow) | {
    "lmsys_rephrased": sum(p["lmsys_rephrased"] for p in pos)
}
out_path.write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
