"""Check each rewrite against its original with a second model; keep only faithful rewordings.

Usage: python -I verify.py <items.text.jsonl> <paraphrases.jsonl> <out_dir> [external]
Writes out_dir/verdicts.jsonl ({key, item_idx, style, same_item, near_verbatim, issue}).
With `external`, paraphrases.jsonl rows carry their own `key` (e.g. the LMSYS GSM8K set).
Resumes; prints counts and costs only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import llm  # noqa: E402

MODEL = "claude-opus-5-5"
BATCH = 8
SYSTEM = """You check rewrites of evaluation-benchmark items for contamination research. Each pair has an ORIGINAL benchmark item and a CANDIDATE rewrite. For each pair decide:

same_item: true if the candidate poses the same item as the original: the same problem or task, with the same essential facts, numbers, named entities and answer options (options may be reworded or reordered), so that someone who had memorized the candidate would have an unfair advantage on the original. false if anything essential was changed, added or dropped (a different number, a missing or extra option, a changed condition, an added solution or answer).

near_verbatim: true if the candidate is almost word-for-word the original (only trivial edits such as punctuation, casing or a few swapped words); false if it is genuinely reworded.

issue: if same_item is false, a short description of what changed, without quoting the item; otherwise "".

Return only a JSON object, with no other text: {"pairs": [{"id": <id>, "same_item": true|false, "near_verbatim": true|false, "issue": "<text>"}]}, one entry per input pair, in input order."""


# For rewrites made from question + answer text (the LMSYS GSM8K set): an appended
# final answer does not make the candidate a different item.
ALLOW_ANSWER = """

Exception for this batch: the candidates were rewritten from the item together with its answer, so a candidate may end with the item's final answer or a short solution. That alone does not make same_item false; judge only whether the question part poses the same problem with the same facts and numbers."""


def main() -> None:
    items_path, para_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    system = (
        SYSTEM + ALLOW_ANSWER
        if len(sys.argv) > 4 and sys.argv[4] == "external-allow-answer"
        else SYSTEM
    )
    out.mkdir(parents=True, exist_ok=True)
    texts = {}
    for line in items_path.open():
        r = json.loads(line)
        texts[r["item_idx"]] = (
            "\n".join(r["fields"]).replace("<|field_sep|>", "\n").strip()
        )
    paras = [json.loads(line) for line in para_path.open()]
    for p in paras:
        p.setdefault("key", f"{p['item_idx']}:{p['style']}")
    vfile = out / "verdicts.jsonl"
    done = (
        {json.loads(line)["key"] for line in vfile.open()} if vfile.exists() else set()
    )
    todo = [p for p in paras if p["key"] not in done]
    batches = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)]
    print(
        f"{len(todo)} pairs in {len(batches)} batches ({len(done)} already done)",
        flush=True,
    )

    def prompt(batch: list[dict]) -> str:
        return json.dumps(
            {
                "pairs": [
                    {"id": k, "original": texts[p["item_idx"]], "candidate": p["text"]}
                    for k, p in enumerate(batch)
                ]
            },
            ensure_ascii=False,
        )

    def check(batch: list[dict], reply: dict) -> list[dict]:
        got = {e["id"]: e for e in reply["pairs"]}
        if set(got) != set(range(len(batch))):
            raise ValueError("pair ids differ")
        rows = []
        for k, p in enumerate(batch):
            e = got[k]
            if not isinstance(e.get("same_item"), bool) or not isinstance(
                e.get("near_verbatim"), bool
            ):
                raise ValueError("bad verdict types")
            rows.append(
                {
                    "key": p["key"],
                    "item_idx": p["item_idx"],
                    "style": p["style"],
                    "same_item": e["same_item"],
                    "near_verbatim": e["near_verbatim"],
                    "issue": e.get("issue", ""),
                    "model": MODEL,
                }
            )
        return rows

    cost = llm.run_batches(
        batches, prompt, check, system, MODEL, vfile, out / "verify.log"
    )
    print(f"done, ${cost:.2f}")


if __name__ == "__main__":
    main()
