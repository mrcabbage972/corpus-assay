"""Pick evaluation items: per benchmark, a dev set (tuning) and a disjoint test set (reporting).

Usage: python -I select_items.py <items.text.jsonl> <out selection.jsonl>
Up to 100 test and 50 dev items per benchmark; benchmarks with fewer than 150 items split 2:1.
Blank items (GPQA, whose text is withheld) are never picked.
"""

import json
import random
import sys
from collections import Counter, defaultdict

SEED = 20261128
rng = random.Random(SEED)
by_bench = defaultdict(list)
for line in open(sys.argv[1]):
    r = json.loads(line)
    if any(f.strip() for f in r["fields"]):
        by_bench[r["benchmark"]].append(r["item_idx"])
rows = []
for b in sorted(by_bench):
    ids = sorted(by_bench[b])
    rng.shuffle(ids)
    n_test = min(100, (2 * len(ids)) // 3)
    n_dev = min(50, len(ids) - n_test)
    rows += [{"item_idx": i, "benchmark": b, "split": "test"} for i in ids[:n_test]]
    rows += [
        {"item_idx": i, "benchmark": b, "split": "dev"}
        for i in ids[n_test : n_test + n_dev]
    ]
with open(sys.argv[2], "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), dict(Counter(r["split"] for r in rows)), "benchmarks", len(by_bench))
