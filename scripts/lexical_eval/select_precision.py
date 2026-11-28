"""Choose the lexical operating point on dev with judged precision.

Usage: python -I select_precision.py <lexeval dir> <split> <labels dir> [min_precision]

For each scanned setting and threshold (>= 0.25, the lowest judged): recall on the
planted docs the n-gram and exact channels miss, the share of background docs with a
candidate, and precision per candidate document (a document counts as correct when
the judge labels one of its candidate items copy or paraphrase). Rule: the highest
recall on missed plants with precision >= min_precision (default 0.5).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import eval_analyze as ea  # noqa: E402

# Every dev background pair whose best score (over the scanned settings) is >= 0.45 is
# labeled; below that only a random sample is, so thresholds start at 0.45.
THRESHOLDS = [round(0.45 + 0.05 * i, 2) for i in range(11)]


def _high_pairs(R: Path, split: str) -> set[tuple[int, int]]:
    """(row, item) pairs scoring >= 0.45 in some scanned setting."""
    out = set()
    for d in R.glob(f"{split}_bg.lex.df*.k*.t0.05"):
        if d.suffix == ".log":
            continue
        for row, cands in ea.lexical(d).items():
            out |= {(row, i) for i, s in cands if s >= 0.45}
    return out


def main() -> None:
    base, split, labels_dir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    min_p = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    R = base / "results"
    meta = [
        json.loads(line)
        for line in open(base / "data" / "eval" / f"{split}_plant_meta.jsonl")
    ]
    n_bg = json.loads((R / f"{split}_bg.ngram" / "_FINAL_SUMMARY.json").read_text())[
        "total_docs_scanned"
    ]
    ngram = ea.records(R / f"{split}_plant.ngram", "item_hits")
    exact = ea.records(R / f"{split}_plant.exact", "exact_hits")
    hit = lambda chan, row: meta[row]["item_idx"] in chan.get(row, set())  # noqa: E731
    missed = [r for r in range(len(meta)) if not (hit(ngram, r) or hit(exact, r))]
    labels = {}
    for line in open(labels_dir / "labels.jsonl"):
        r = json.loads(line)
        _, row, item = r["key"].rsplit(":", 2)
        labels[(int(row), int(item))] = r["label"] in ("copy", "paraphrase")

    rows = []
    for plant_dir in sorted(R.glob(f"{split}_plant.lex.df*.k*.t0.05")):
        if plant_dir.suffix == ".log":
            continue
        tag = plant_dir.name.split(".lex.")[1]
        bg_dir = R / f"{split}_bg.lex.{tag}"
        if not (bg_dir / "_FINAL_SUMMARY.json").exists():
            continue
        pl, bg = ea.lexical(plant_dir), ea.lexical(bg_dir)
        for t in THRESHOLDS:
            found = sum(
                any(i == meta[r]["item_idx"] and s >= t for i, s in pl.get(r, []))
                for r in missed
            )
            cand_docs = {r: [i for i, s in c if s >= t] for r, c in bg.items()}
            cand_docs = {r: v for r, v in cand_docs.items() if v}
            judged = [
                r for r, v in cand_docs.items() if all((r, i) in labels for i in v)
            ]
            good = sum(1 for r in judged if any(labels[(r, i)] for i in cand_docs[r]))
            prec = good / len(judged) if judged else float("nan")
            rows.append(
                dict(
                    tag=tag.replace(".t0.05", ""),
                    t=t,
                    recall_missed=found / len(missed),
                    bg_docs=len(cand_docs),
                    bg_rate=len(cand_docs) / n_bg,
                    judged=len(judged),
                    true_docs=good,
                    precision=prec,
                )
            )
    low = [
        json.loads(line) for line in open(base / "judge" / "dev_bg_pairs_todo.jsonl")
    ]
    low_keys = {p["key"] for p in low if p["score"] is not None and p["score"] < 0.45}
    low_keys |= {
        f"dev_bg:{r}:{i}" for (r, i) in labels if (r, i) not in _high_pairs(R, split)
    }
    low_lab = [
        labels[tuple(map(int, k.rsplit(":", 2)[1:]))]
        for k in low_keys
        if tuple(map(int, k.rsplit(":", 2)[1:])) in labels
    ]
    lo, hi = ea.wilson(sum(low_lab), len(low_lab))
    print(
        f"pairs with best score < 0.45 (random sample): {sum(low_lab)}/{len(low_lab)} copy or paraphrase = "
        f"{sum(low_lab) / max(1, len(low_lab)):.1%} [{lo:.1%}, {hi:.1%}]"
    )
    ok = [r for r in rows if r["judged"] >= 20 and r["precision"] >= min_p]
    print(
        f"{split}: {len(missed)} planted docs missed by n-gram+exact; {n_bg} background docs"
    )
    print(
        f"{'setting':10} {'thr':>5} {'recall(missed)':>14} {'bg docs':>8} {'bg rate':>8} {'true docs':>9} {'precision':>9}"
    )
    for r in sorted(rows, key=lambda r: -r["recall_missed"]):
        if r["precision"] >= min_p - 0.15 and r["judged"] >= 10:
            lo, hi = ea.wilson(r["true_docs"], r["judged"])
            print(
                f"{r['tag']:10} {r['t']:5.2f} {r['recall_missed']:14.1%} {r['bg_docs']:8d} {r['bg_rate']:8.2%} {r['true_docs']:9d} {r['precision']:9.0%} [{lo:.0%}, {hi:.0%}]"
            )
    if ok:
        best = max(ok, key=lambda r: (r["recall_missed"], r["precision"]))
        print(
            f"\nchosen (precision >= {min_p:.0%}): {best['tag']} t={best['t']}: recall on missed {best['recall_missed']:.1%}, "
            f"precision {best['precision']:.0%} ({best['true_docs']}/{best['judged']}), bg rate {best['bg_rate']:.2%}"
        )


if __name__ == "__main__":
    main()
