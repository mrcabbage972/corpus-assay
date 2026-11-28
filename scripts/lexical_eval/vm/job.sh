#!/usr/bin/env bash
# On the VM (as run): setup, fetch + convert one MixtureVitae shard, rebuild the lexical
# sidecar, plant the test items, timed scans, judge excerpts. Writes /mnt/d/DONE or FAILED.
#   LEX_DF, LEX_K, LEX_T: the frozen lexical settings; SHARD, SHARD_SIZE, SHARD_SHA: the shard.
set -euo pipefail
D=/mnt/d; B=$D/bundle; O=$D/out; mkdir -p $O
trap 'echo "FAILED at line $LINENO" > $D/FAILED' ERR
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a $O/job.log; }

# --- setup
if [ ! -x $D/venv/bin/corpus-assay ]; then
  log setup
  sudo apt-get update -y -q && sudo apt-get install -y -q python3-venv python3-dev build-essential pkg-config pigz curl time
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q
  . "$HOME/.cargo/env"
  python3 -m venv $D/venv
  $D/venv/bin/pip install -q -U pip maturin orjson
  (cd $D/src && $D/venv/bin/maturin build --release -q -i $D/venv/bin/python -o $D/wheels)
  $D/venv/bin/pip install -q $D/wheels/*.whl
fi
CA=$D/venv/bin/corpus-assay; PY=$D/venv/bin/python
$CA --version | tee -a $O/job.log
lscpu | grep -E "Model name|^CPU\(s\)" | tee -a $O/job.log

# --- shard
if [ ! -f $D/pq/.done ]; then
  log fetch $SHARD
  mkdir -p $D/gz $D/pq
  f=$D/gz/shard.jsonl.gz
  curl -sSL --retry 5 -o $f "https://huggingface.co/datasets/ontocord/MixtureVitae-v1-decontaminated/resolve/0b412b40468bb1806290a6e8ea2db45073de7192/$SHARD"
  [ "$(stat -c %s $f)" = "$SHARD_SIZE" ] && [ "$(sha256sum $f | cut -d' ' -f1)" = "$SHARD_SHA" ] || { log "shard size/sha mismatch"; exit 1; }
  log convert
  $PY - $f $D/pq <<'PYEOF'
import gzip, sys, orjson, pyarrow as pa, pyarrow.parquet as pq
f, out = sys.argv[1], sys.argv[2]
ids, texts, k, row = [], [], 0, 0
def flush():
    global ids, texts, k
    if ids:
        pq.write_table(pa.table({"id": ids, "text": texts}), f"{out}/mv-{k:04d}.parquet", compression="zstd", row_group_size=20000)
        k += 1; ids, texts = [], []
with gzip.open(f, "rb") as fh:
    for line in fh:
        if not line.strip():
            continue
        d = orjson.loads(line)
        ids.append(f"mv:{row}"); texts.append(d.get("text") or ""); row += 1
        if len(ids) == 200_000:
            flush()
flush()
print(f"rows {row} chunks {k}")
PYEOF
  touch $D/pq/.done
fi
du -sh $D/pq | tee -a $O/job.log

# --- lexical sidecar, rebuilt here; its postings must match the local build
$CA build-lexical-index --index $B/idx/E.native --out $D/E.native.lexical --max-df $LEX_DF | tee -a $O/job.log
$PY - $D/E.native.lexical > $O/lexical_postings.sha256 <<'PYEOF'
import hashlib, struct, sys
with open(sys.argv[1], "rb") as f:
    f.seek(36); (n,) = struct.unpack("<Q", f.read(8)); f.seek(n, 1)
    print(hashlib.sha256(f.read()).hexdigest())
PYEOF

# --- planted MixtureVitae documents
$PY $B/vm_plant.py $B/idx/E.native.items.text.jsonl $B $D/pq $D/plant | tee -a $O/job.log

CFG=$B/cfg_n13_h1_off.yaml; XCFG=$B/cfg_exact_all.yaml
LEX=(--lexical-index $D/E.native.lexical --lexical-threshold $LEX_T --lexical-min-features $LEX_K --lexical-max-candidates 5)
scan() {  # name input index [extra]
  local name=$1 in=$2 ix=$3; shift 3
  rm -rf $O/$name
  local t0=$(date +%s.%N)
  $CA scan --input $in --index $B/idx/$ix --out-dir $O/$name --config $CFG --text-key text --no-split --all-records "$@" > $O/$name.log 2>&1
  local t1=$(date +%s.%N)
  echo "$name $(awk "BEGIN{print $t1 - $t0}")" | tee -a $O/timings.txt
}

# --- recall on planted MixtureVitae docs
scan mv_plant.ngram $D/plant/mv_plant.parquet E.native --workers 32
$CA scan --input $D/plant/mv_plant.parquet --index $B/idx/EQ.native --out-dir $O/mv_plant.exact --config $XCFG --text-key text --no-split --all-records --workers 32 --exact-channel all > $O/mv_plant.exact.log 2>&1
scan mv_plant.lex $D/plant/mv_plant.parquet E.native --workers 32 "${LEX[@]}"

# --- full shard, 32 workers, alternating without / with the lexical channel
for round in 1 2; do
  scan full.ngram.r$round $D/pq E.native --workers 32
  scan full.lex.r$round $D/pq E.native --workers 32 "${LEX[@]}"
done

# --- one worker on a 20,000-document sample, alternating, three rounds
$PY -c "import pyarrow.parquet as pq,sys; pq.write_table(pq.read_table(sys.argv[1]).slice(0,20000), sys.argv[2])" $D/pq/mv-0000.parquet $D/sample20k.parquet
for round in 1 2 3; do
  scan one.ngram.r$round $D/sample20k.parquet E.native --workers 1 --rows-per-task 0
  scan one.lex.r$round $D/sample20k.parquet E.native --workers 1 --rows-per-task 0 "${LEX[@]}"
done
# Per-process memory of a worker with the lexical index loaded.
/usr/bin/time -v $CA scan --input $D/sample20k.parquet --index $B/idx/E.native --out-dir $O/mem.lex --config $CFG --text-key text --no-split --workers 1 --rows-per-task 0 "${LEX[@]}" 2> $O/mem.lex.time >/dev/null || true
/usr/bin/time -v $CA scan --input $D/sample20k.parquet --index $B/idx/E.native --out-dir $O/mem.ngram --config $CFG --text-key text --no-split --workers 1 --rows-per-task 0 2> $O/mem.ngram.time >/dev/null || true

# --- judge excerpts for a sample of the full shard's lexical candidates
$PY $B/vm_pairs.py $B/idx/E.native.items.text.jsonl $D/pq $O/full.lex.r1 300 $O/mv_judge_pairs.jsonl | tee -a $O/job.log

log done
tar -C $D -czf $D/results.tgz out
touch $D/DONE
