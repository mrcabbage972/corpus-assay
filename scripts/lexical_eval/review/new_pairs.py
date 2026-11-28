"""Judge pairs for the candidates that only the filter-first order keeps.

Usage: python -I new_pairs.py <name> <scan out dir> <input parquet> <lexical index>
                              <items.text.jsonl> <harness dir> <out pairs.jsonl>

For every document where the scan's top-5 cap was full: rescore with no cap, keep the
first 5 candidates with lcs >= 19, and write those the as-run order (top 5, then the
filter) dropped, in judge.py's pair format with the same excerpt rule as
vm_corpora/pairs_corpus.py (judge.Locator around the best window).
"""

from __future__ import annotations

import glob
import json
import random
import sys

import pyarrow.parquet as pq

name, out_dir, src, lexical, items_path, harness, out = sys.argv[1:8]
sys.path.insert(0, harness)
import judge  # noqa: E402

from corpus_assay._native import (  # noqa: E402
    lexical_score_texts,
    light_normalize,
    longest_common_substring,
)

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


cap: dict[int, dict] = {}
for f in glob.glob(f"{out_dir}/lexical_candidates/*.ndjson"):
    for line in open(f):
        r = json.loads(line)
        if len(r["candidates"]) >= K:
            cap[r["row_index"]] = r
items = {
    json.loads(line)["item_idx"]: item_whole(json.loads(line)["fields"])
    for line in open(items_path)
}
pf = pq.ParquetFile(src)
cols = [c for c in ("text", "source") if c in pf.schema_arrow.names]
texts: dict[int, tuple[str, str | None]] = {}
offset = 0
for rg in range(pf.num_row_groups):
    n = pf.metadata.row_group(rg).num_rows
    want = [i - offset for i in cap if offset <= i < offset + n]
    if want:
        t = pf.read_row_group(rg, columns=cols)
        for i in want:
            src_val = t.column("source")[i].as_py() if "source" in cols else None
            texts[offset + i] = (t.column("text")[i].as_py(), src_val)
    offset += n

loc = judge.Locator()
rng = random.Random(f"cap:{name}")
rows = []
for row in sorted(texts):
    text, source = texts[row]
    cands = lexical_score_texts(lexical, [text], 0.45, 15, 10**6)[0]
    light = light_normalize(text)
    lcs = {c[0]: longest_common_substring(items.get(c[0], ""), light) for c in cands}
    asrun = {c[0] for c in cands[:K] if lcs[c[0]] >= CUT}
    first = [c for c in cands if lcs[c[0]] >= CUT][:K]
    for c in first:
        if c[0] in asrun:
            continue
        rows.append(
            {
                "key": f"{name}:{row}:{c[0]}",
                "group": f"{name}_cap",
                "row": row,
                "item_idx": c[0],
                "score": c[1],
                "lcs_chars": lcs[c[0]],
                "channels": cap[row]["channels"],
                "source": source,
                "stratum": "filter_first_only",
                "excerpt": loc.excerpt(text, (c[3], c[4]), rng),
            }
        )
with open(out, "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
print(json.dumps({"name": name, "cap_docs": len(cap), "new_pairs": len(rows)}))
