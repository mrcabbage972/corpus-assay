"""Build the evaluation corpora: planted dev/test documents and two background halves.

Usage: python -I prep_eval.py <items.text.jsonl> <tulu.parquet> <bg.parquet> <lexeval dir>

- Background: the 50,000 tulu3 conversations of the earlier run (bg.parquet), split by
  row into dev (first half) and test (second half).
- Hosts: other tulu3 conversations (never in the background), one per planted item.
- Planted docs: each selected item, in its split, inserted at a paragraph boundary of
  its host as `verbatim` (the item text), `reword` and `restructure` (LLM rewrites the
  verifier judged faithful and not near-verbatim), and, for GSM8K test items, the
  LMSYS GPT-4 rephrasing (`lmsys_gpt4`) when judged faithful.

Writes data/eval/{dev,test}_{plant,bg}.parquet (id, text) and {dev,test}_plant_meta.jsonl.
Prints counts only.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SEED = 20261129


def conversation(messages) -> str:
    return "\n\n".join(m["content"] for m in messages or [] if m and m.get("content"))


def ok_rewrites(para: Path, verdicts: Path) -> dict[str, dict]:
    ok = {}
    good = {}
    for line in verdicts.open():
        v = json.loads(line)
        good[v["key"]] = v["same_item"] and not v["near_verbatim"]
    for line in para.open():
        p = json.loads(line)
        key = p.get("key", f"{p['item_idx']}:{p['style']}")
        if good.get(key):
            ok[key] = p
    return ok


def main() -> None:
    items_path, tulu, bg_path, base = map(Path, sys.argv[1:5])
    out = base / "data" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    texts, bench = {}, {}
    for line in items_path.open():
        r = json.loads(line)
        texts[r["item_idx"]] = (
            "\n".join(" ".join(f) if isinstance(f, list) else f for f in r["fields"])
            .replace("<|field_sep|>", "\n")
            .strip()
        )
        bench[r["item_idx"]] = r["benchmark"]
    sel = [json.loads(line) for line in (base / "data" / "selection.jsonl").open()]
    split_of = {s["item_idx"]: s["split"] for s in sel}
    rewrites = ok_rewrites(
        base / "data/para/paraphrases.jsonl", base / "data/para/verdicts.jsonl"
    )
    lmsys = ok_rewrites(
        base / "data/lmsys/paraphrases.jsonl", base / "data/lmsys_v2/verdicts.jsonl"
    )

    bg = pq.read_table(bg_path)
    bg_ids = set(bg.column("id").to_pylist())
    half = bg.num_rows // 2
    pq.write_table(bg.slice(0, half), out / "dev_bg.parquet", row_group_size=2000)
    pq.write_table(bg.slice(half), out / "test_bg.parquet", row_group_size=2000)

    # Hosts: tulu3 conversations outside the background sample.
    pf = pq.ParquetFile(tulu)
    n_needed = len(sel) + len(lmsys) + 500
    candidates = [i for i in range(pf.metadata.num_rows)]
    rng.shuffle(candidates)
    wanted = set(candidates[: n_needed * 2])
    hosts: list[tuple[str, str]] = []
    start = 0
    for g in range(pf.num_row_groups):
        rows = pf.metadata.row_group(g).num_rows
        local = sorted(i - start for i in wanted if start <= i < start + rows)
        if local:
            t = pf.read_row_group(g, columns=["id", "messages"]).take(pa.array(local))
            for rid, msgs in zip(
                t.column("id").to_pylist(), t.column("messages").to_pylist()
            ):
                text = conversation(msgs)
                if text and rid not in bg_ids:
                    hosts.append((str(rid), text))
        start += rows
    rng.shuffle(hosts)

    host_iter = iter(hosts)
    docs = {"dev": [], "test": []}
    meta = {"dev": [], "test": []}

    def plant(
        split: str, item: int, variant: str, text: str, host: tuple[str, str]
    ) -> None:
        hid, htext = host
        paras = htext.split("\n\n")
        pos = random.Random(f"{SEED}:{item}").randint(0, len(paras))
        doc = "\n\n".join(paras[:pos] + [text] + paras[pos:])
        pid = f"{variant}:{item}:{hid}"
        docs[split].append((pid, doc))
        meta[split].append(
            {
                "id": pid,
                "variant": variant,
                "item_idx": item,
                "benchmark": bench[item],
                "split": split,
            }
        )

    for s in sel:
        i, split = s["item_idx"], s["split"]
        host = next(host_iter)
        plant(split, i, "verbatim", texts[i], host)
        for style in ("reword", "restructure"):
            p = rewrites.get(f"{i}:{style}")
            if p:
                plant(split, i, style, p["text"], host)
    for key, p in sorted(lmsys.items()):
        i = p["item_idx"]
        if split_of.get(i) == "dev":
            continue  # tuning saw this item
        plant("test", i, "lmsys_gpt4", p["text"], next(host_iter))

    for split in ("dev", "test"):
        ids = [d[0] for d in docs[split]]
        pq.write_table(
            pa.table({"id": ids, "text": [d[1] for d in docs[split]]}),
            out / f"{split}_plant.parquet",
            row_group_size=1000,
        )
        with (out / f"{split}_plant_meta.jsonl").open("w") as f:
            for m in meta[split]:
                f.write(json.dumps(m) + "\n")
        print(split, len(ids), dict(Counter(m["variant"] for m in meta[split])))
    print(
        "background dev/test",
        half,
        bg.num_rows - half,
        "hosts used",
        sum(len(v) for v in meta.values()),
    )


if __name__ == "__main__":
    main()
