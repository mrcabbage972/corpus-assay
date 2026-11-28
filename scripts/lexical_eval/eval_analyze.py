"""Recall / background-rate analysis of lexical scans against the n-gram and exact channels.

Usage: python -I eval_analyze.py <lexeval dir> <split> [df K threshold]
Without a fixed setting, sweeps every lexical scan of the split and, per budget on the
share of background docs with a candidate, the threshold meeting it. With one, prints
that setting's per-variant and per-benchmark results. Aggregates and ids only.
"""

from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

THRESHOLDS = [round(0.05 + 0.05 * i, 2) for i in range(20)]
BUDGETS = [0.0025, 0.005, 0.01, 0.02]
VARIANTS = ["verbatim", "reword", "restructure", "lmsys_gpt4"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def records(out: Path, key: str) -> dict[int, set[int]]:
    rows: dict[int, set[int]] = defaultdict(set)
    for f in glob.glob(str(out / "contaminated_docs" / "*.ndjson")):
        for line in open(f):
            r = json.loads(line)
            rows[r["row_index"]] |= {h["item_id"] for h in r.get(key) or []}
    return rows


def lexical(out: Path) -> dict[int, list[tuple[int, float]]]:
    rows: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for f in glob.glob(str(out / "lexical_candidates" / "*.ndjson")):
        for line in open(f):
            r = json.loads(line)
            rows[r["row_index"]] += [
                (c["item_id"], c["score"]) for c in r["candidates"]
            ]
    return rows


def main() -> None:
    base, split = Path(sys.argv[1]), sys.argv[2]
    fixed = sys.argv[3:6]
    R = base / "results"
    meta = [
        json.loads(line)
        for line in open(base / "data" / "eval" / f"{split}_plant_meta.jsonl")
    ]
    n_bg = json.loads((R / f"{split}_bg.ngram" / "_FINAL_SUMMARY.json").read_text())[
        "total_docs_scanned"
    ]
    ngram = records(R / f"{split}_plant.ngram", "item_hits")
    exact = records(R / f"{split}_plant.exact", "exact_hits")
    bg_flagged = set(records(R / f"{split}_bg.ngram", "item_hits"))
    hit = lambda chan, row: meta[row]["item_idx"] in chan.get(row, set())  # noqa: E731
    by_var: dict[str, list[int]] = defaultdict(list)
    for row, m in enumerate(meta):
        by_var[m["variant"]].append(row)
    variants = [v for v in VARIANTS if by_var.get(v)]
    missed = [r for r in range(len(meta)) if not (hit(ngram, r) or hit(exact, r))]

    print(f"## {split}: {len(meta)} planted docs, {n_bg} background docs")
    print(f"{'variant':12} {'docs':>5} {'ngram':>7} {'exact':>7} {'either':>7}")
    for v in variants:
        rows = by_var[v]
        f = lambda c: sum(hit(c, r) for r in rows) / len(rows)  # noqa: E731
        either = sum(hit(ngram, r) or hit(exact, r) for r in rows) / len(rows)
        print(f"{v:12} {len(rows):5} {f(ngram):7.1%} {f(exact):7.1%} {either:7.1%}")

    def evaluate(plant_dir: Path, bg_dir: Path, t: float) -> dict:
        pl, bg = lexical(plant_dir), lexical(bg_dir)

        def found(r: int) -> bool:
            return any(i == meta[r]["item_idx"] and s >= t for i, s in pl.get(r, []))

        rec = {v: sum(found(r) for r in by_var[v]) / len(by_var[v]) for v in variants}
        new = sum(found(r) for r in missed) / max(1, len(missed))
        bg_any = sum(1 for cands in bg.values() if any(s >= t for _, s in cands)) / n_bg
        bg_clean_any = sum(
            1
            for r, cands in bg.items()
            if r not in bg_flagged and any(s >= t for _, s in cands)
        ) / max(1, n_bg - len(bg_flagged))
        cand_bg = (
            sum(sum(1 for _, s in cands if s >= t) for cands in bg.values()) / n_bg
        )
        wrong = sum(
            sum(1 for i, s in pl.get(r, []) if s >= t and i != meta[r]["item_idx"])
            for r in range(len(meta))
        ) / len(meta)
        return dict(
            recall=rec,
            new=new,
            bg_any=bg_any,
            bg_clean_any=bg_clean_any,
            cand_bg=cand_bg,
            wrong_per_plant=wrong,
            found=found,
        )

    if fixed:
        df, k, t = fixed[0], fixed[1], float(fixed[2])
        e = evaluate(
            R / f"{split}_plant.lex.df{df}.k{k}", R / f"{split}_bg.lex.df{df}.k{k}", t
        )
        print(f"\n## lexical df{df} K{k} t{t}")
        for v in variants:
            n = len(by_var[v])
            kk = round(e["recall"][v] * n)
            lo, hi = wilson(kk, n)
            print(
                f"  {v:12} recall {e['recall'][v]:6.1%}  [{lo:.1%}, {hi:.1%}]  (n={n})"
            )
        kk = round(e["new"] * len(missed))
        lo, hi = wilson(kk, len(missed))
        print(
            f"  found among the {len(missed)} planted docs n-gram+exact missed: {e['new']:.1%} [{lo:.1%}, {hi:.1%}]"
        )
        kk = round(e["bg_any"] * n_bg)
        lo, hi = wilson(kk, n_bg)
        print(
            f"  background docs with a candidate: {e['bg_any']:.2%} [{lo:.2%}, {hi:.2%}] ({kk}); not n-gram flagged: {e['bg_clean_any']:.2%}; candidates/doc {e['cand_bg']:.4f}"
        )
        print(f"  wrong-item candidates per planted doc: {e['wrong_per_plant']:.3f}")
        print(
            "\n  per benchmark (verbatim / reword / restructure; n-gram+exact on reword):"
        )
        bench: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for row, m in enumerate(meta):
            bench[m["benchmark"]][m["variant"]].append(row)
        for b in sorted(bench):
            cells = []
            for v in ("verbatim", "reword", "restructure"):
                rows = bench[b].get(v, [])
                cells.append(
                    f"{sum(e['found'](r) for r in rows) / len(rows):5.0%}"
                    if rows
                    else "    -"
                )
            rw = bench[b].get("reword", [])
            base_rw = (
                sum(hit(ngram, r) or hit(exact, r) for r in rw) / len(rw)
                if rw
                else math.nan
            )
            print(
                f"    {b:18} n={len(bench[b]['verbatim']):3} {' '.join(cells)}   ng+ex reword {base_rw:5.0%}"
            )
        return

    print(
        "\n## sweep: per budget on background docs with a candidate, the lowest threshold meeting it"
    )
    print(
        f"{'setting':12} {'budget':>7} {'thr':>5} "
        + " ".join(f"{v[:11]:>11}" for v in variants)
        + f" {'new':>7} {'bg any':>7} {'wrong/pl':>8}"
    )
    for plant_dir in sorted(R.glob(f"{split}_plant.lex.df*.k*")):
        if plant_dir.suffix == ".log":
            continue
        tag = plant_dir.name.split(".lex.")[1]
        bg_dir = R / f"{split}_bg.lex.{tag}"
        if (
            not (bg_dir / "_FINAL_SUMMARY.json").exists()
            or not (plant_dir / "_FINAL_SUMMARY.json").exists()
        ):
            continue
        evals = {t: evaluate(plant_dir, bg_dir, t) for t in THRESHOLDS}
        for b in BUDGETS:
            ok = [t for t in THRESHOLDS if evals[t]["bg_any"] <= b]
            if not ok:
                print(f"{tag:12} {b:7.2%}  none")
                continue
            t = min(ok)
            e = evals[t]
            print(
                f"{tag:12} {b:7.2%} {t:5.2f} "
                + " ".join(f"{e['recall'][v]:11.1%}" for v in variants)
                + f" {e['new']:7.1%} {e['bg_any']:7.2%} {e['wrong_per_plant']:8.3f}"
            )


if __name__ == "__main__":
    main()
