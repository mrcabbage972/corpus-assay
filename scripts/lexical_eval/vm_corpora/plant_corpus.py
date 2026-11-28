"""Plant the test items into a corpus sample's host documents (as run on the GCP VM).

Usage: python plant_corpus.py <items.text.jsonl> <bundle dir> <hosts.parquet> <out dir>

Hosts are taken in order from hosts.parquet (a random sample of the corpus, disjoint
from the background sample). Each test item is planted at a random paragraph break of
its host as `verbatim`, `reword` and `restructure` (rewrites judged faithful), and each
GSM8K test item as `lmsys_gpt4`. Writes <out>/plant.parquet (id, text) and
plant_meta.jsonl. Prints counts only.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SEED = 20261128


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
    items_path, bundle, hosts_path, out = map(Path, sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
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
    rewrites = ok_rewrites(
        bundle / "para_paraphrases.jsonl", bundle / "para_verdicts.jsonl"
    )
    lmsys = ok_rewrites(
        bundle / "lmsys_paraphrases.jsonl", bundle / "lmsys_verdicts.jsonl"
    )
    hosts = pq.read_table(hosts_path, columns=["id", "text"])
    host_iter = iter(
        zip(hosts.column("id").to_pylist(), hosts.column("text").to_pylist())
    )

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
                "host": hid,
            }
        )

    for s in sel:
        if s["split"] != "test":
            continue
        i = s["item_idx"]
        host = next(host_iter)
        plant(i, "verbatim", texts[i], host)
        for style in ("reword", "restructure"):
            p = rewrites.get(f"{i}:{style}")
            if p:
                plant(i, style, p["text"], host)
    for key in sorted(lmsys):
        p = lmsys[key]
        if split_of.get(p["item_idx"]) != "dev":
            plant(p["item_idx"], "lmsys_gpt4", p["text"], next(host_iter))

    pq.write_table(
        pa.table({"id": [d[0] for d in docs], "text": [d[1] for d in docs]}),
        out / "plant.parquet",
        row_group_size=1000,
    )
    with (out / "plant_meta.jsonl").open("w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    print("planted", len(docs), dict(Counter(m["variant"] for m in meta)))


if __name__ == "__main__":
    main()
