"""Uniform random sample of documents from a whole corpus (as run on the GCP VM).

Usage:
  python sample_corpus.py jsonl   <files.tsv> <base url> <work dir> <n> <seed> <processes>
  python sample_corpus.py parquet <files.tsv> <base url> <work dir> <n> <seed>

files.tsv: a `# repo<TAB>revision` line, then `path<TAB>size<TAB>sha256` per file. A file
is fetched from `<base url>/<path>` (resumable, size and sha256 checked) and deleted
once read.

jsonl: every file is read once. Its non-blank lines are counted, and a uniform
reservoir of r_f lines is kept (Algorithm L), with r_f = 5 * n * size_f / total_size
+ 5000. Then the n documents are allocated to the files in proportion to their line
counts (largest remainder) and drawn from the reservoirs. Every document of the corpus
has the same chance of being drawn. A file whose allocation exceeds its reservoir is
reported in population.json (`short`); the draw is then not uniform for that file.

parquet: n rows are drawn uniformly from all rows of all files, using their row counts.

Writes <work dir>/sample.parquet (`id`, `text`, `source`: the file's directory, in
random order) and population.json (per-file counts and allocations). Prints counts only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def read_list(path: str) -> tuple[str, str, list[tuple[str, int, str]]]:
    with open(path) as f:
        repo, rev = f.readline().lstrip("# ").rstrip("\n").split("\t")
        files = []
        for line in f:
            p, size, sha = line.rstrip("\n").split("\t")
            files.append((p, int(size), sha))
    return repo, rev, files


def fetch(url: str, dest: Path, size: int, sha: str) -> None:
    for attempt in range(8):
        if dest.exists() and dest.stat().st_size == size:
            break
        subprocess.run(
            ["curl", "-sSL", "--retry", "5", "-C", "-", "-o", str(dest), url],
            check=False,
        )
        if dest.exists() and dest.stat().st_size > size:
            dest.unlink()  # a bad resume: start over
        time.sleep(
            min(30, 2**attempt)
            if not (dest.exists() and dest.stat().st_size == size)
            else 0
        )
    if not dest.exists() or dest.stat().st_size != size:
        raise RuntimeError(
            f"{dest.name}: size {dest.stat().st_size if dest.exists() else 0} != {size}"
        )
    h = hashlib.sha256()
    with dest.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != sha:
        dest.unlink()
        raise RuntimeError(f"{dest.name}: sha256 mismatch")


def _uniform(rng: random.Random) -> float:
    """A uniform draw in (0, 1), as Algorithm L takes logarithms of it."""
    while True:
        u = rng.random()
        if u > 0.0:
            return u


def reservoir_file(job: tuple) -> dict:
    """Count a JSON-lines file's records and keep a uniform reservoir of them."""
    idx, path, size, sha, base_url, work, r, seed = job
    work = Path(work)
    done = work / "res" / f"{idx:05d}.json"
    if done.exists():
        return json.loads(done.read_text())
    dest = work / "dl" / f"{idx:05d}.gz"
    fetch(f"{base_url}/{path}", dest, size, sha)
    rng = random.Random(f"{seed}:{path}")
    res: list[tuple[int, bytes]] = []
    n = 0
    w = math.exp(math.log(_uniform(rng)) / r)
    nxt = r + math.floor(math.log(_uniform(rng)) / math.log(1 - w))
    unzip = "pigz" if shutil.which("pigz") else "gzip"
    proc = subprocess.Popen(
        [unzip, "-dc", str(dest)], stdout=subprocess.PIPE, bufsize=1 << 22
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        if not line.strip():
            continue
        if n < r:
            res.append((n, line))
        elif n == nxt:
            res[rng.randrange(r)] = (n, line)
            w *= math.exp(math.log(_uniform(rng)) / r)
            nxt += math.floor(math.log(_uniform(rng)) / math.log(1 - w)) + 1
        n += 1
    if proc.wait() != 0:
        raise RuntimeError(f"{path}: {unzip} failed")
    with (work / "res" / f"{idx:05d}.lines").open("wb") as f:
        for lineno, line in res:
            f.write(f"{lineno}\t".encode() + line.rstrip(b"\n") + b"\n")
    dest.unlink()
    out = {"idx": idx, "path": path, "count": n, "reservoir": len(res)}
    done.write_text(json.dumps(out))
    print(f"[{time.strftime('%H:%M:%S')}] {idx} {path}: {n} docs", flush=True)
    return out


def allocate(counts: list[int], n: int) -> list[int]:
    total = sum(counts)
    raw = [n * c / total for c in counts]
    alloc = [math.floor(x) for x in raw]
    for i in sorted(range(len(counts)), key=lambda i: raw[i] - alloc[i], reverse=True)[
        : n - sum(alloc)
    ]:
        alloc[i] += 1
    return alloc


def write_sample(
    work: Path, ids: list[str], texts: list[str], sources: list[str], seed: int
) -> None:
    order = list(range(len(ids)))
    random.Random(f"{seed}:shuffle").shuffle(order)
    # Large strings: 200k documents can hold more than 2 GB of text.
    table = pa.table(
        {
            "id": [ids[i] for i in order],
            "text": pa.array([texts[i] for i in order], type=pa.large_string()),
            "source": [sources[i] for i in order],
        }
    )
    pq.write_table(table, work / "sample.parquet", row_group_size=5000)


def main_jsonl(
    files_tsv: str, base_url: str, work: Path, n: int, seed: int, processes: int
) -> None:
    repo, rev, files = read_list(files_tsv)
    (work / "res").mkdir(parents=True, exist_ok=True)
    (work / "dl").mkdir(parents=True, exist_ok=True)
    total_size = sum(s for _, s, _ in files)
    jobs = [
        (i, p, s, h, base_url, str(work), int(5 * n * s / total_size) + 5000, seed)
        for i, (p, s, h) in enumerate(files)
    ]
    jobs.sort(key=lambda j: -j[2])  # big files first
    with Pool(processes) as pool:
        stats = sorted(
            pool.imap_unordered(reservoir_file, jobs), key=lambda s: s["idx"]
        )
    alloc = allocate([s["count"] for s in stats], n)
    ids, texts, sources, short = [], [], [], []
    for s, a in zip(stats, alloc):
        rows = [
            line.split(b"\t", 1)
            for line in (work / "res" / f"{s['idx']:05d}.lines")
            .read_bytes()
            .splitlines()
        ]
        if a > len(rows):
            short.append({"path": s["path"], "allocated": a, "reservoir": len(rows)})
        for lineno, raw in random.Random(f"{seed}:draw:{s['path']}").sample(
            rows, min(a, len(rows))
        ):
            ids.append(f"{s['path']}:{int(lineno)}")
            texts.append(json.loads(raw).get("text") or "")
            sources.append(s["path"].rsplit("/", 1)[0])
    write_sample(work, ids, texts, sources, seed)
    pop = {
        "repo": repo,
        "revision": rev,
        "files": len(files),
        "documents": sum(s["count"] for s in stats),
        "sampled": len(ids),
        "short": short,
        "per_file": [
            {"path": s["path"], "count": s["count"], "allocated": a}
            for s, a in zip(stats, alloc)
        ],
    }
    (work / "population.json").write_text(json.dumps(pop, indent=1))
    print(
        f"{repo}: {pop['documents']} documents in {len(files)} files; sampled {len(ids)}; short files {len(short)}"
    )


def main_parquet(files_tsv: str, base_url: str, work: Path, n: int, seed: int) -> None:
    repo, rev, files = read_list(files_tsv)
    (work / "dl").mkdir(parents=True, exist_ok=True)
    local = []
    for i, (p, s, h) in enumerate(files):
        dest = work / "dl" / f"{i:05d}.parquet"
        fetch(f"{base_url}/{p}", dest, s, h)
        local.append((p, dest, pq.ParquetFile(dest).metadata.num_rows))
    total = sum(r for _, _, r in local)
    picks = sorted(random.Random(f"{seed}:rows").sample(range(total), n))
    ids, texts, sources = [], [], []
    start = 0
    for p, dest, rows in local:
        mine = [x - start for x in picks if start <= x < start + rows]
        if mine:
            t = pq.read_table(dest, columns=["text"])
            t = t.set_column(0, "text", t.column("text").cast(pa.large_string())).take(
                pa.array(mine)
            )
            ids += [f"{p}:{x}" for x in mine]
            texts += t.column("text").to_pylist()
            sources += [p.rsplit("/", 1)[0]] * len(mine)
        start += rows
    write_sample(work, ids, texts, sources, seed)
    pop = {
        "repo": repo,
        "revision": rev,
        "files": len(files),
        "documents": total,
        "sampled": len(ids),
        "per_file": [{"path": p, "count": r} for p, _, r in local],
    }
    (work / "population.json").write_text(json.dumps(pop, indent=1))
    for _, dest, _ in local:
        dest.unlink()
    print(f"{repo}: {total} rows in {len(files)} files; sampled {len(ids)}")


if __name__ == "__main__":
    mode = sys.argv[1]
    args = sys.argv[2:]
    os.environ.setdefault("PYTHONHASHSEED", "0")
    if mode == "jsonl":
        main_jsonl(
            args[0], args[1], Path(args[2]), int(args[3]), int(args[4]), int(args[5])
        )
    else:
        main_parquet(args[0], args[1], Path(args[2]), int(args[3]), int(args[4]))
