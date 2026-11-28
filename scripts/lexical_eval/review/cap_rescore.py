"""Rescore the documents where the top-5 cap was full, with no cap and the LCS filter first.

Usage: python -I cap_rescore.py <scan out dir> <input parquet> <lexical index> <items.text.jsonl> <name>

Prints, for that scan: documents rescored, LCS-passing pairs kept by the pipeline as run
(top 5, then lcs >= 19), pairs kept with the filter first (lcs >= 19, then top 5), and
the pairs that only the filter-first order keeps (unjudged), with their item ids.
"""

from __future__ import annotations

import glob
import json
import sys
from collections import Counter

import pyarrow.parquet as pq

from corpus_assay._native import (
    lexical_score_texts,
    light_normalize,
    longest_common_substring,
)

out, src, lexical, items_path, name = sys.argv[1:6]
CUT, K = 19, 5


def item_whole(fields: list) -> str:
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


cap_rows: dict[int, list[dict]] = {}
for f in glob.glob(f"{out}/lexical_candidates/*.ndjson"):
    for line in open(f):
        r = json.loads(line)
        if len(r["candidates"]) >= K:
            cap_rows[r["row_index"]] = r["candidates"]
items = {}
bench = {}
for line in open(items_path):
    r = json.loads(line)
    items[r["item_idx"]] = item_whole(r["fields"])
    bench[r["item_idx"]] = r["benchmark"]

pf = pq.ParquetFile(src)
texts: dict[int, str] = {}
offset = 0
for rg in range(pf.num_row_groups):
    n = pf.metadata.row_group(rg).num_rows
    want = [i - offset for i in cap_rows if offset <= i < offset + n]
    if want:
        col = pf.read_row_group(rg, columns=["text"]).column("text")
        for i in want:
            texts[offset + i] = col[i].as_py()
    offset += n

rows = sorted(texts)
kept_asrun = kept_first = 0
new_pairs = []
mismatch = 0
for b in range(0, len(rows), 50):
    chunk = rows[b : b + 50]
    scored = lexical_score_texts(lexical, [texts[r] for r in chunk], 0.45, 15, 10**6)
    for row, cands in zip(chunk, scored):
        light = light_normalize(texts[row])
        ranked = [c[0] for c in cands]
        if ranked[:K] != [c["item_id"] for c in cap_rows[row]]:
            mismatch += 1
        lcs = {i: longest_common_substring(items.get(i, ""), light) for i in ranked}
        asrun = {i for i in ranked[:K] if lcs[i] >= CUT}
        first = [i for i in ranked if lcs[i] >= CUT][:K]
        kept_asrun += len(asrun)
        kept_first += len(first)
        new_pairs += [(row, i) for i in first if i not in asrun]
print(
    json.dumps(
        {
            "name": name,
            "cap_hit_docs": len(cap_rows),
            "rescored": len(rows),
            "top5_mismatch_vs_scan": mismatch,
            "lcs_pairs_as_run": kept_asrun,
            "lcs_pairs_filter_first": kept_first,
            "new_pairs": len(new_pairs),
            "new_pair_docs": len({r for r, _ in new_pairs}),
            "new_pairs_by_benchmark": dict(Counter(bench[i] for _, i in new_pairs)),
        }
    )
)
