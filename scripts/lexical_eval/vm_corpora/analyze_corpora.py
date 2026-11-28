"""Report the three-corpus run: candidate rates, judged precision, planted recall.

Usage: python -I analyze_corpora.py <results dir (the VM's out/)> <labels.jsonl> [cut]

Per corpus (FineWeb sample-10BT, Comma v0.1, MixtureVitae v1; uniform random samples):
- background: documents scanned, flagged by the n-gram channel, by the exact channel,
  and with lexical candidates without the shared-run filter and with it (lcs >= cut);
- precision of candidate pairs (copy or paraphrase, by the judge), from the stratified
  sample: the kept stratum alone (with the filter), and the size-weighted mix of both
  strata (without it), with 95% intervals;
- the same for pairs in documents neither other channel flagged;
- per source, the kept-stratum precision where 10+ pairs were judged;
- planted test items in that corpus's own hosts: recall per form, and on the plants the
  n-gram and exact channels miss, without and with the filter.
"""

from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

CORPORA = ("fineweb", "comma", "mixturevitae")
REWRITES = ("reword", "restructure", "lmsys_gpt4")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, c - h / d), min(1.0, c + h / d))


def weighted(strata: list[tuple[int, int, int]]) -> tuple[float, float, float]:
    """(estimate, low, high) of a proportion from strata (size N, judged n, real k)."""
    total = sum(N for N, _, _ in strata)
    est = sum(N * k / n for N, n, k in strata if n) / total
    var = sum((N / total) ** 2 * (k / n) * (1 - k / n) / n for N, n, k in strata if n)
    half = 1.96 * math.sqrt(var)
    return est, max(0.0, est - half), min(1.0, est + half)


def flagged_rows(out: Path, key: str | None = None) -> set[int]:
    rows = set()
    for f in glob.glob(str(out / "contaminated_docs" / "*.ndjson")):
        for line in open(f):
            r = json.loads(line)
            if key is None or r.get(key):
                rows.add(r["row_index"])
    return rows


def items_by_row(out: Path, key: str) -> dict[int, set[int]]:
    rows: dict[int, set[int]] = defaultdict(set)
    for f in glob.glob(str(out / "contaminated_docs" / "*.ndjson")):
        for line in open(f):
            r = json.loads(line)
            rows[r["row_index"]] |= {h["item_id"] for h in r.get(key) or []}
    return rows


def candidates(out: Path) -> dict[int, list[tuple[int, int]]]:
    rows: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for f in glob.glob(str(out / "lexical_candidates" / "*.ndjson")):
        for line in open(f):
            r = json.loads(line)
            rows[r["row_index"]] += [
                (c["item_id"], c["lcs_chars"]) for c in r["candidates"]
            ]
    return rows


def pct(x: float) -> str:
    return "  n/a" if math.isnan(x) else f"{x:5.1%}"


def main() -> None:
    res, labels_path = Path(sys.argv[1]), Path(sys.argv[2])
    cut = int(sys.argv[3]) if len(sys.argv) > 3 else 19
    labels = {}
    for line in open(labels_path):
        r = json.loads(line)
        labels[r["key"]] = r["label"] in ("copy", "paraphrase")
    for corpus in CORPORA:
        pop = json.loads((res / f"{corpus}.population.json").read_text())
        bg = json.loads((res / f"{corpus}.bg.lex" / "_FINAL_SUMMARY.json").read_text())
        n_docs = bg["total_docs_scanned"]
        ngram = flagged_rows(res / f"{corpus}.bg.lex")
        exact = flagged_rows(res / f"{corpus}.bg.exact")
        cands = candidates(res / f"{corpus}.bg.lex")
        any_docs = len(cands)
        kept_docs = sum(any(lcs >= cut for _, lcs in c) for c in cands.values())
        print(
            f"\n## {corpus}: {pop['repo']} @ {pop['revision'][:12]}, {pop['documents']:,} documents in {pop['files']} files; "
            f"sample {pop['sampled']:,} (short files: {len(pop.get('short', []))})"
        )
        print(
            f"  background scanned {n_docs:,}; n-gram flagged {len(ngram):,} ({len(ngram) / n_docs:.2%}); exact flagged {len(exact):,} ({len(exact) / n_docs:.2%})"
        )
        print(
            f"  lexical candidate docs: {any_docs:,} ({any_docs / n_docs:.2%}) without the filter, {kept_docs:,} ({kept_docs / n_docs:.2%}) with lcs >= {cut}"
        )
        pairs = [json.loads(line) for line in open(res / f"{corpus}.pairs.jsonl")]
        judged = [p for p in pairs if p["key"] in labels]
        if len(judged) < len(pairs):
            print(f"  WARNING: {len(pairs) - len(judged)} sampled pairs have no label")
        for name, sel in (
            ("all candidate pairs", lambda p: True),
            (
                "pairs in docs no other channel flagged",
                lambda p: not p["channels"] and p["row"] not in exact,
            ),
        ):
            strata = []
            for s in ("kept", "dropped"):
                rows = [p for p in judged if p["stratum"] == s and sel(p)]
                size = next((p["stratum_size"] for p in pairs if p["stratum"] == s), 0)
                frac = len(rows) / max(1, sum(1 for p in judged if p["stratum"] == s))
                strata.append(
                    (size * frac, len(rows), sum(labels[p["key"]] for p in rows))
                )
            (Nk, nk, kk), (Nd, nd, kd) = strata
            lo, hi = wilson(kk, nk)
            est, wlo, whi = (
                weighted([s for s in strata if s[0] > 0])
                if (Nk + Nd)
                else (math.nan,) * 3
            )
            print(
                f"  {name}: with the filter {kk}/{nk} real = {pct(kk / nk if nk else math.nan)} [{pct(lo)}, {pct(hi)}]; "
                f"dropped stratum {kd}/{nd}; without the filter (weighted) {pct(est)} [{pct(wlo)}, {pct(whi)}]"
            )
        by_source = defaultdict(lambda: [0, 0])
        for p in judged:
            if p["stratum"] == "kept":
                by_source[p["source"]][0] += 1
                by_source[p["source"]][1] += labels[p["key"]]
        shown = [
            f"{s} {k}/{n}"
            for s, (n, k) in sorted(by_source.items(), key=lambda x: -x[1][0])
            if n >= 10
        ]
        if shown:
            print(
                "  kept-stratum precision by source (10+ judged): " + ", ".join(shown)
            )
        meta = [json.loads(line) for line in open(res / f"{corpus}.plant_meta.jsonl")]
        ng = items_by_row(res / f"{corpus}.plant.ngram", "item_hits")
        ex = items_by_row(res / f"{corpus}.plant.exact", "exact_hits")
        pl = candidates(res / f"{corpus}.plant.lex")

        def hit(chan: dict[int, set[int]], r: int) -> bool:
            return meta[r]["item_idx"] in chan.get(r, set())

        def found(r: int, c: int) -> bool:
            return any(
                i == meta[r]["item_idx"] and lcs >= c for i, lcs in pl.get(r, [])
            )

        by_var = defaultdict(list)
        for r, m in enumerate(meta):
            by_var[m["variant"]].append(r)
        missed = [r for r in range(len(meta)) if not (hit(ng, r) or hit(ex, r))]
        for c in (0, cut):
            cells = [
                f"{v} {sum(found(r, c) for r in by_var[v]) / len(by_var[v]):.1%}"
                for v in ("verbatim", *REWRITES)
            ]
            k = sum(found(r, c) for r in missed)
            lo, hi = wilson(k, len(missed))
            print(
                f"  planted (hosts from {corpus}), lcs >= {c:2}: "
                + ", ".join(cells)
                + f"; missed by n-gram+exact found {k}/{len(missed)} = {k / len(missed):.1%} [{lo:.1%}, {hi:.1%}]"
            )
        base = [
            f"{v} {sum(hit(ng, r) or hit(ex, r) for r in by_var[v]) / len(by_var[v]):.1%}"
            for v in ("verbatim", *REWRITES)
        ]
        print("  planted, n-gram + exact: " + ", ".join(base))
    t = defaultdict(list)
    path = res / "timings.txt"
    if path.exists():
        for line in open(path):
            name, sec = line.split()
            if name.startswith("time."):
                t[name.rsplit(".r", 1)[0]].append(float(sec))
        if t:
            print(
                "\n## Timing on the FineWeb background (32 workers): "
                + "; ".join(f"{k} {sum(v) / len(v):.1f} s {v}" for k, v in t.items())
            )


if __name__ == "__main__":
    main()
