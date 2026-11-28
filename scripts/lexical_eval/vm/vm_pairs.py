"""On the VM: judge pairs for a uniform sample of a full-shard lexical scan's candidates.

Usage: python vm_pairs.py <items.text.jsonl> <shard parquet dir> <scan out dir> <n> <out pairs.jsonl>
Each pair carries the excerpt around the candidate's best window (see judge.Locator).
"""

import glob
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import judge  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

items, shard_dir, scan_dir, n, out = (
    sys.argv[1],
    Path(sys.argv[2]),
    Path(sys.argv[3]),
    int(sys.argv[4]),
    sys.argv[5],
)
pairs = []
for f in sorted(glob.glob(str(scan_dir / "lexical_candidates" / "*.ndjson"))):
    stem = Path(f).name[: -len(".ndjson")]
    for line in open(f):
        r = json.loads(line)
        for c in r["candidates"]:
            pairs.append(
                (
                    stem,
                    r["row_index"],
                    c["item_id"],
                    tuple(c["window"]),
                    c["score"],
                    r["channels"],
                )
            )
rng = random.Random(1307)
sample = rng.sample(pairs, min(n, len(pairs)))
loc = judge.Locator()
by_chunk = {}
for p in sample:
    by_chunk.setdefault(p[0], []).append(p)
rows = []
for stem, ps in sorted(by_chunk.items()):
    texts = pq.read_table(shard_dir / f"{stem}.parquet", columns=["text"]).column(
        "text"
    )
    for stem_, row, item, window, score, channels in ps:
        rows.append(
            {
                "key": f"mv:{stem}:{row}:{item}",
                "group": "mv_candidates",
                "row": row,
                "item_idx": item,
                "score": score,
                "channels": channels,
                "excerpt": loc.excerpt(texts[row].as_py(), window, rng),
            }
        )
with open(out, "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
print("candidate pairs", len(pairs), "sampled", len(rows))
