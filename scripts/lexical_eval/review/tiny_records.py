"""Keep the records shorter than 26 UTF-8 bytes (the n-gram floor at n=13) of a parquet file.

Usage: python -I tiny_records.py <in.parquet> <out.parquet> <name>
"""

import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq

src, out, name = sys.argv[1], sys.argv[2], sys.argv[3]
f = pq.ParquetFile(src)
ids, texts, total, empty = [], [], 0, 0
for rg in range(f.num_row_groups):
    t = f.read_row_group(rg, columns=["id", "text"])
    for i, x in zip(t.column("id").to_pylist(), t.column("text").to_pylist()):
        total += 1
        n = len((x or "").encode("utf-8"))
        if n == 0:
            empty += 1
        elif n < 26:
            ids.append(str(i))
            texts.append(x)
pq.write_table(pa.table({"id": ids, "text": texts}), out)
print(
    json.dumps(
        {"name": name, "records": total, "empty": empty, "under_26_bytes": len(ids)}
    )
)
