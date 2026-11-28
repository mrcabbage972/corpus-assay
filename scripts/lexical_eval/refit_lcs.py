"""Choose --lexical-min-lcs on dev from the scanner's own lcs_chars, report it on test.

Usage: python -I refit_lcs.py <work dir> [setting dir suffix] [min_retention]

Reads lexical scans that recorded lcs_chars (results/<split>_{plant,bg}.lex.<suffix>,
default df10.k15.t0.45). Positives: planted rewrites whose candidates include the
planted item. Natural pairs: background candidates with their judge labels (copy or
paraphrase = real). The cut-off is the one with the highest dev precision (per
candidate document) that keeps at least min_retention (default 0.9) of the dev
planted rewrites. Test is only reported, once.
"""

from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REWRITES = ("reword", "restructure", "lmsys_gpt4")
LABEL_DIRS = {"dev": "dev_bg", "test": "test_bg"}
KEY_PREFIX = {"dev": "dev_bg", "test": "test_bg_candidates"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def records(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for f in sorted(glob.glob(str(path / "lexical_candidates" / "*.ndjson")))
        for line in open(f)
    ]


def load(base: Path, split: str, suffix: str) -> tuple[list[dict], list[dict]]:
    meta = [
        json.loads(line)
        for line in open(base / "data" / "eval" / f"{split}_plant_meta.jsonl")
    ]
    planted = []
    for r in records(base / "results" / f"{split}_plant.lex.{suffix}"):
        m = meta[r["row_index"]]
        for c in r["candidates"]:
            if c["item_id"] == m["item_idx"]:
                planted.append({"variant": m["variant"], "lcs": c["lcs_chars"]})
    labels = {}
    for line in open(base / "judge" / LABEL_DIRS[split] / "labels.jsonl"):
        r = json.loads(line)
        labels[r["key"]] = r["label"] in ("copy", "paraphrase")
    docs = []
    missing = 0
    for r in records(base / "results" / f"{split}_bg.lex.{suffix}"):
        cands = []
        for c in r["candidates"]:
            key = f"{KEY_PREFIX[split]}:{r['row_index']}:{c['item_id']}"
            if key not in labels:
                missing += 1
                continue
            cands.append((c["lcs_chars"], labels[key]))
        docs.append({"row": r["row_index"], "channels": r["channels"], "cands": cands})
    if missing:
        raise SystemExit(f"{split}: {missing} candidate pairs have no label")
    return planted, docs


def evaluate(
    planted: list[dict], docs: list[dict], cut: int, only_new: bool = False
) -> dict:
    out = {}
    for v in ("verbatim", *REWRITES):
        rows = [p for p in planted if p["variant"] == v]
        out[v] = sum(p["lcs"] >= cut for p in rows) / len(rows) if rows else math.nan
    rw = [p for p in planted if p["variant"] in REWRITES]
    out["rewrites"] = sum(p["lcs"] >= cut for p in rw) / len(rw)
    sel = [d for d in docs if not (only_new and d["channels"])]
    kept = [[real for lcs, real in d["cands"] if lcs >= cut] for d in sel]
    kept = [k for k in kept if k]
    out["docs"] = len(kept)
    out["true_docs"] = sum(any(k) for k in kept)
    out["precision"] = out["true_docs"] / len(kept) if kept else math.nan
    all_true = sum(any(real for _, real in d["cands"]) for d in sel)
    out["true_kept"] = (out["true_docs"], all_true)
    return out


def show(name: str, e: dict) -> None:
    lo, hi = wilson(e["true_docs"], e["docs"])
    tk, ta = e["true_kept"]
    print(
        f"  {name:28} rewrites kept {e['rewrites']:6.1%} ("
        + ", ".join(f"{v} {e[v]:.0%}" for v in REWRITES if not math.isnan(e[v]))
        + f"; verbatim {e['verbatim']:.0%}) | candidate docs {e['docs']:4} precision {e['precision']:6.1%} [{lo:.0%}, {hi:.0%}] | real docs kept {tk}/{ta}"
    )


def main() -> None:
    base = Path(sys.argv[1])
    suffix = sys.argv[2] if len(sys.argv) > 2 else "df10.k15.t0.45"
    min_ret = float(sys.argv[3]) if len(sys.argv) > 3 else 0.9
    dev_p, dev_d = load(base, "dev", suffix)
    test_p, test_d = load(base, "test", suffix)
    print(
        f"dev: {len(dev_p)} planted pairs, {len(dev_d)} candidate docs; test: {len(test_p)} planted pairs, {len(test_d)} candidate docs"
    )
    cuts = sorted(
        {p["lcs"] for p in dev_p} | {lcs for d in dev_d for lcs, _ in d["cands"]}
    )
    best = None
    for cut in cuts:
        e = evaluate(dev_p, dev_d, cut)
        if e["rewrites"] < min_ret:
            break
        if best is None or e["precision"] > best[1]["precision"]:
            best = (cut, e)
    cut = best[0]
    print(
        f"\nchosen on dev: --lexical-min-lcs {cut} (keep >= {min_ret:.0%} of dev planted rewrites)"
    )
    show("dev, no filter", evaluate(dev_p, dev_d, 0))
    show(f"dev, min_lcs {cut}", best[1])
    print("\ntest (reported once):")
    show("test, no filter", evaluate(test_p, test_d, 0))
    show(f"test, min_lcs {cut}", evaluate(test_p, test_d, cut))
    print("  test, docs no other channel flagged:")
    show("    no filter", evaluate(test_p, test_d, 0, only_new=True))
    show(f"    min_lcs {cut}", evaluate(test_p, test_d, cut, only_new=True))
    curve = defaultdict(dict)
    for c in (10, 15, 19, 25, 30, 40, 60):
        for split, (p, d) in (("dev", (dev_p, dev_d)), ("test", (test_p, test_d))):
            curve[c][split] = evaluate(p, d, c)
    print(
        "\ncurve (rewrites kept / precision): "
        + "; ".join(
            f"{c}: dev {v['dev']['rewrites']:.0%}/{v['dev']['precision']:.0%}, test {v['test']['rewrites']:.0%}/{v['test']['precision']:.0%}"
            for c, v in curve.items()
        )
    )


if __name__ == "__main__":
    main()
