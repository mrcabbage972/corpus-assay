"""Agreement of a candidate judge with the Opus labels, on the binary decision used for
precision (copy or paraphrase vs anything else) and on the five labels.

Usage: python -I agreement.py <lexeval dir> <candidate labels dir>
"""

import collections
import json
import sys
from pathlib import Path

base, cand_dir = Path(sys.argv[1]), Path(sys.argv[2])
POS = {"copy", "paraphrase"}
opus = {}
for d in ("validation_v2", "test_bg"):
    for line in open(base / "judge" / d / "labels.jsonl"):
        r = json.loads(line)
        opus[r["key"]] = r
cand = {
    json.loads(line)["key"]: json.loads(line)
    for line in open(cand_dir / "labels.jsonl")
}
keys = sorted(opus.keys() & cand.keys())
print(f"pairs labeled by both: {len(keys)} (opus {len(opus)}, candidate {len(cand)})")

for group_name, sel in [
    ("all", lambda g: True),
    ("planted + random (validation)", lambda g: g != "test_bg_candidates"),
    ("natural candidates (test background)", lambda g: g == "test_bg_candidates"),
]:
    ks = [k for k in keys if sel(opus[k]["group"])]
    if not ks:
        continue
    tab = collections.Counter(
        (opus[k]["label"] in POS, cand[k]["label"] in POS) for k in ks
    )
    agree = (tab[(True, True)] + tab[(False, False)]) / len(ks)
    five = sum(opus[k]["label"] == cand[k]["label"] for k in ks) / len(ks)
    opus_pos = tab[(True, True)] + tab[(True, False)]
    cand_pos = tab[(True, True)] + tab[(False, True)]
    print(f"\n{group_name}: n={len(ks)}")
    print(f"  binary agreement {agree:.1%}; five-label agreement {five:.1%}")
    print(
        f"  Opus positive: {opus_pos}, candidate positive: {cand_pos}; both {tab[(True, True)]}, "
        f"Opus only {tab[(True, False)]}, candidate only {tab[(False, True)]}"
    )
    if opus_pos:
        print(
            f"  candidate finds {tab[(True, True)] / opus_pos:.1%} of Opus positives; "
            f"{tab[(False, True)] / max(1, cand_pos):.1%} of its positives are Opus negatives"
        )
    conf = collections.Counter(
        (opus[k]["label"], cand[k]["label"])
        for k in ks
        if opus[k]["label"] != cand[k]["label"]
    )
    print("  disagreements (opus -> candidate):", dict(conf.most_common(8)))
