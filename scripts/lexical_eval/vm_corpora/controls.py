"""Positive controls: datasets with documented rephrased benchmark samples (as run on the VM).

Usage: python controls.py <files_controls.tsv> <name> <work dir>

LMSYS (llm-decontaminator) reports rephrased test samples in these training sets:
MATHInstruct before 30 Sep 2023 (769 of the 5,000 MATH test problems), WizardLM-Evol-
Instruct 143k (75 MMLU questions) and FLAN CoT 184k (76 MMLU questions). Fetches one of
them (size and sha256 checked) and writes <work dir>/<name>.parquet with `id`, `text`
and `source`:
- mathinstruct: instruction + output, source = the record's `source`;
- wizardlm: the conversation's turns, source = "wizardlm";
- flancot: inputs + targets, source = `task_name`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from sample_corpus import fetch  # noqa: E402


def main() -> None:
    files, name, work = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    work.mkdir(parents=True, exist_ok=True)
    spec = next(
        line.rstrip("\n").split("\t")
        for line in open(files)
        if not line.startswith("#") and line.split("\t")[0] == name
    )
    _, repo, rev, path, size, sha = spec
    dest = work / f"{name}.raw"
    fetch(
        f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}",
        dest,
        int(size),
        sha,
    )
    texts, sources = [], []
    if name == "mathinstruct":
        for r in json.loads(dest.read_text()):
            texts.append(f"{r.get('instruction') or ''}\n\n{r.get('output') or ''}")
            sources.append(r.get("source") or "")
    elif name == "wizardlm":
        for r in json.loads(dest.read_text()):
            texts.append(
                "\n\n".join(t.get("value") or "" for t in r.get("conversations") or [])
            )
            sources.append("wizardlm")
    elif name == "flancot":
        t = pq.read_table(dest, columns=["inputs", "targets", "task_name"])
        for i, o, s in zip(
            t.column("inputs").to_pylist(),
            t.column("targets").to_pylist(),
            t.column("task_name").to_pylist(),
        ):
            texts.append(f"{i or ''}\n\n{o or ''}")
            sources.append(s or "")
    else:
        raise SystemExit(f"unknown control {name}")
    pq.write_table(
        pa.table(
            {
                "id": [f"{name}:{i}" for i in range(len(texts))],
                "text": pa.array(texts, type=pa.large_string()),
                "source": sources,
            }
        ),
        work / f"{name}.parquet",
        row_group_size=5000,
    )
    dest.unlink()
    print(f"{name}: {repo} @ {rev[:12]}, {len(texts)} records")


if __name__ == "__main__":
    main()
