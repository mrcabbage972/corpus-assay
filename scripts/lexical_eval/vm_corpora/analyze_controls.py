"""Report the positive controls: what each channel finds where LMSYS documents rephrased
benchmark samples.

Usage: python -I analyze_controls.py <results dir (out_controls/)> <labels.jsonl> <items.text.jsonl> [cut]

Controls and their documented benchmark (LMSYS llm-decontaminator counts):
mathinstruct - MATH500 (769 of the 5,000 MATH test problems rephrased; MATH500 is a
500-problem subset), wizardlm - mmlu (75), flancot - mmlu (76).

Per control: candidate pairs per stratum (lcs_chars >= cut or not), judged labels, and
for the documented benchmark: judged real pairs, the estimated real pairs among all
candidates (stratum size x judged share), distinct items in judged real pairs, and how
many of those pairs neither the n-gram nor the exact channel flagged. Also the distinct
documented-benchmark items the n-gram and exact channels flag.
"""

from __future__ import annotations

import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

DOCUMENTED = {
    "mathinstruct": ("MATH500", 769, 5000),
    "wizardlm": ("mmlu", 75, 14042),
    "flancot": ("mmlu", 76, 14042),
}


def by_row(out: Path, key: str) -> dict[int, set[int]]:
    rows: dict[int, set[int]] = defaultdict(set)
    for f in glob.glob(str(out / "contaminated_docs" / "*.ndjson")):
        for line in open(f):
            r = json.loads(line)
            rows[r["row_index"]] |= {h["item_id"] for h in r.get(key) or []}
    return rows


def main() -> None:
    res, labels_path, items_path = (
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
    )
    cut = int(sys.argv[4]) if len(sys.argv) > 4 else 19
    bench = {
        json.loads(line)["item_idx"]: json.loads(line)["benchmark"]
        for line in open(items_path)
    }
    labels = {
        json.loads(line)["key"]: json.loads(line)["label"] for line in open(labels_path)
    }
    for name, (bm, lmsys_n, lmsys_of) in DOCUMENTED.items():
        lex = json.loads((res / f"{name}.bg.lex" / "_FINAL_SUMMARY.json").read_text())
        ng = by_row(res / f"{name}.bg.lex", "item_hits")
        ex = by_row(res / f"{name}.bg.exact", "exact_hits")
        pairs = [json.loads(line) for line in open(res / f"{name}.pairs.jsonl")]
        judged = [p for p in pairs if p["key"] in labels]
        sizes = {p["stratum"]: p["stratum_size"] for p in pairs}
        n_judged = Counter(p["stratum"] for p in judged)
        print(
            f"\n## {name}: {lex['total_docs_scanned']:,} records; documented: {lmsys_n} of {lmsys_of} {bm} items rephrased (LMSYS)"
        )
        print(
            f"  n-gram flagged {lex['total_contaminated']:,} records; lexical candidate records {lex['total_lexical_candidate_docs']:,}; "
            f"pairs kept by lcs >= {cut}: {sizes.get('kept', 0):,}, below: {sizes.get('dropped', 0):,}"
        )
        for s in ("kept", "dropped"):
            c = Counter(labels[p["key"]] for p in judged if p["stratum"] == s)
            print(f"  {s:8} judged {n_judged[s]:3}: {dict(c.most_common())}")
        ng_items = {i for items in ng.values() for i in items if bench[i] == bm}
        ex_items = {i for items in ex.values() for i in items if bench[i] == bm}
        print(
            f"  {bm} items flagged: n-gram {len(ng_items)}, exact {len(ex_items)}, either {len(ng_items | ex_items)}"
        )
        for s in ("kept", "dropped"):
            real = [
                p
                for p in judged
                if p["stratum"] == s
                and bench[p["item_idx"]] == bm
                and labels[p["key"]] in ("copy", "paraphrase")
            ]
            if not n_judged[s]:
                continue
            est = sizes[s] * len(real) / n_judged[s]
            only = [
                p
                for p in real
                if not p["channels"] and p["item_idx"] not in ex.get(p["row"], set())
            ]
            kinds = Counter(labels[p["key"]] for p in real)
            print(
                f"  {bm} real pairs, {s}: judged {len(real)} ({dict(kinds)}), estimated among all candidates {est:.0f}; "
                f"distinct items in judged {len({p['item_idx'] for p in real})}; not flagged by n-gram or exact {len(only)}"
            )
        other = Counter(
            bench[p["item_idx"]]
            for p in judged
            if labels[p["key"]] in ("copy", "paraphrase") and bench[p["item_idx"]] != bm
        )
        if other:
            print(
                f"  real pairs of other benchmarks (judged): {dict(other.most_common(6))}"
            )


if __name__ == "__main__":
    main()
