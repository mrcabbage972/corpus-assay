"""On the VM: plant the test items into MixtureVitae documents.

Usage: python vm_plant.py <items.text.jsonl> <bundle dir> <shard parquet dir> <out dir>

Hosts are random documents of the shard (seeded). Each test item is planted as
`verbatim`, `reword` and `restructure` (rewrites judged faithful), and GSM8K test items
as `lmsys_gpt4`, exactly as prep_eval.py does with tulu3 hosts. Writes
<out>/mv_plant.parquet (id, text) and mv_plant_meta.jsonl. Prints counts only.
"""

from __future__ import annotations

import glob
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SEED = 20261130


def ok_rewrites(para: Path, verdicts: Path) -> dict[str, dict]:
    good = {}
    for line in verdicts.open():
        v = json.loads(line)
        good[v["key"]] = v["same_item"] and not v["near_verbatim"]
    out = {}
    for line in para.open():
        p = json.loads(line)
        key = p.get("key", f"{p['item_idx']}:{p['style']}")
        if good.get(key):
            out[key] = p
    return out


def main() -> None:
    items_path, bundle, shard_dir, out = map(Path, sys.argv[1:5])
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
    sel = [json.loads(line) for line in (bundle / "selection.jsonl").open()]
    split_of = {s["item_idx"]: s["split"] for s in sel}
    test = [s["item_idx"] for s in sel if s["split"] == "test"]
    rewrites = ok_rewrites(
        bundle / "para_paraphrases.jsonl", bundle / "para_verdicts.jsonl"
    )
    lmsys = ok_rewrites(
        bundle / "lmsys_paraphrases.jsonl", bundle / "lmsys_verdicts.jsonl"
    )
    lmsys_items = sorted(
        p["item_idx"] for p in lmsys.values() if split_of.get(p["item_idx"]) != "dev"
    )

    chunks = sorted(glob.glob(str(shard_dir / "*.parquet")))
    sizes = [pq.ParquetFile(c).metadata.num_rows for c in chunks]
    total = sum(sizes)
    n_hosts = len(test) + len(lmsys_items)
    picks = sorted(rng.sample(range(total), n_hosts))
    hosts: list[tuple[str, str]] = []
    start = 0
    for chunk, n in zip(chunks, sizes):
        local = [p - start for p in picks if start <= p < start + n]
        if local:
            t = pq.read_table(chunk, columns=["id", "text"])
            # A 200k-row chunk can hold more than 2 GB of text: 64-bit offsets for take().
            t = t.set_column(1, "text", t.column("text").cast(pa.large_string())).take(
                pa.array(local)
            )
            hosts += list(zip(t.column("id").to_pylist(), t.column("text").to_pylist()))
        start += n
    rng.shuffle(hosts)
    host_iter = iter(hosts)

    docs, meta = [], []

    def plant(item: int, variant: str, text: str, host: tuple[str, str]) -> None:
        hid, htext = host
        paras = (htext or "").split("\n\n")
        pos = random.Random(f"{SEED}:{item}").randint(0, len(paras))
        pid = f"{variant}:{item}:{hid}"
        docs.append((pid, "\n\n".join(paras[:pos] + [text] + paras[pos:])))
        meta.append(
            {
                "id": pid,
                "variant": variant,
                "item_idx": item,
                "benchmark": bench[item],
                "split": "test",
            }
        )

    for i in test:
        host = next(host_iter)
        plant(i, "verbatim", texts[i], host)
        for style in ("reword", "restructure"):
            p = rewrites.get(f"{i}:{style}")
            if p:
                plant(i, style, p["text"], host)
    for key in sorted(lmsys):
        p = lmsys[key]
        if split_of.get(p["item_idx"]) == "dev":
            continue
        plant(p["item_idx"], "lmsys_gpt4", p["text"], next(host_iter))

    pq.write_table(
        pa.table({"id": [d[0] for d in docs], "text": [d[1] for d in docs]}),
        out / "mv_plant.parquet",
        row_group_size=1000,
    )
    with (out / "mv_plant_meta.jsonl").open("w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    print(
        "planted",
        len(docs),
        dict(Counter(m["variant"] for m in meta)),
        "from shard rows",
        total,
    )


if __name__ == "__main__":
    main()
