"""Judge pairs for a corpus sample's lexical candidates, stratified by the shared run.

Usage: python pairs_corpus.py <corpus> <background.parquet> <scan out dir> <per stratum> <cut> <out.jsonl>

The candidate pairs of a scan run with --lexical-min-lcs 0 fall in two strata,
lcs_chars >= cut (kept by the default filter) and below it. Up to <per stratum>
pairs are drawn uniformly from each. Every pair records its stratum and the
stratum's size, so precision without the filter is the size-weighted mix and with
the filter is the first stratum's. The excerpt is the document around the best
window (judge.Locator).
"""

from __future__ import annotations

import glob
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import judge  # noqa: E402


def main() -> None:
    corpus, bg_path, scan_dir, per, cut, out = (
        sys.argv[1],
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        int(sys.argv[4]),
        int(sys.argv[5]),
        sys.argv[6],
    )
    pairs = {"kept": [], "dropped": []}
    for f in sorted(glob.glob(str(scan_dir / "lexical_candidates" / "*.ndjson"))):
        for line in open(f):
            r = json.loads(line)
            for c in r["candidates"]:
                stratum = "kept" if c["lcs_chars"] >= cut else "dropped"
                pairs[stratum].append((r["row_index"], c, r["channels"]))
    rng = random.Random(f"pairs:{corpus}")
    names = pq.read_schema(bg_path).names
    texts = pq.read_table(
        bg_path, columns=[c for c in ("text", "source") if c in names]
    )
    text_col = texts.column("text")
    source_col = texts.column("source") if "source" in names else None
    loc = judge.Locator()
    rows = []
    for stratum, items in pairs.items():
        for row, c, channels in rng.sample(items, min(per, len(items))):
            rows.append(
                {
                    "key": f"{corpus}:{row}:{c['item_id']}",
                    "group": corpus,
                    "row": row,
                    "item_idx": c["item_id"],
                    "score": c["score"],
                    "lcs_chars": c["lcs_chars"],
                    "channels": channels,
                    "source": source_col[row].as_py()
                    if source_col is not None
                    else None,
                    "stratum": stratum,
                    "stratum_size": len(items),
                    "excerpt": loc.excerpt(
                        text_col[row].as_py(), tuple(c["window"]), rng
                    ),
                }
            )
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(corpus, {k: len(v) for k, v in pairs.items()}, "sampled", len(rows))


if __name__ == "__main__":
    main()
