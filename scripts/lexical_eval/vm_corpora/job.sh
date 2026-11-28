#!/usr/bin/env bash
# On the GCP VM (as run): random samples of FineWeb, Comma v0.1 and MixtureVitae v1,
# planted test items, lexical-channel scans, judge pairs and timings.
# Writes /mnt/d/DONE or /mnt/d/FAILED; results in /mnt/d/out, samples copied to $GCS.
#   GCS: gs:// prefix for the samples; N: background documents per corpus (default 200000);
#   HOSTS: host documents per corpus (default 5000); PROCS: parallel downloads (default 16).
set -euo pipefail
D=/mnt/d; B=$D/bundle; O=$D/out; H=$D/src/scripts/lexical_eval; mkdir -p $O
trap 'echo "FAILED at line $LINENO" > $D/FAILED' ERR
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a $O/job.log; }
N=${N:-200000}; HOSTS=${HOSTS:-5000}; PROCS=${PROCS:-16}; : "${GCS:?}"

if [ ! -x $D/venv/bin/corpus-assay ]; then
  log setup
  sudo apt-get update -y -q && sudo apt-get install -y -q python3-venv python3-dev build-essential pkg-config pigz curl time
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q
  . "$HOME/.cargo/env"
  python3 -m venv $D/venv
  $D/venv/bin/pip install -q -U pip maturin
  (cd $D/src && $D/venv/bin/maturin build --release -q -i $D/venv/bin/python -o $D/wheels)
  $D/venv/bin/pip install -q $D/wheels/*.whl
fi
CA=$D/venv/bin/corpus-assay; PY=$D/venv/bin/python
command -v gcloud > /dev/null || { log "gcloud not found"; exit 1; }
$CA --version | tee -a $O/job.log
nproc | tee -a $O/job.log

# The lexical index, rebuilt here; its postings must equal the local build's.
$CA build-lexical-index --index $B/idx/E.native --out $D/E.native.lexical --max-df 10 | tee -a $O/job.log
$PY - $D/E.native.lexical > $O/lexical_postings.sha256 <<'PYEOF'
import hashlib, struct, sys
with open(sys.argv[1], "rb") as f:
    f.seek(36); (n,) = struct.unpack("<Q", f.read(8)); f.seek(n, 1)
    print(hashlib.sha256(f.read()).hexdigest())
PYEOF
[ "$(cat $O/lexical_postings.sha256)" = "$EXPECTED_POSTINGS_SHA" ] || { log "postings differ from the local build"; exit 1; }

CFG=$H/configs/ngram13_min_hits1.yaml; XCFG=$H/configs/exact_all.yaml
LEX=(--lexical-index $D/E.native.lexical --lexical-threshold 0.45 --lexical-min-features 15 --lexical-max-candidates 5)
scan() {  # name input index [extra]
  local name=$1 in=$2 ix=$3; shift 3
  [ -f $O/$name/_FINAL_SUMMARY.json ] && return
  rm -rf $O/$name
  local t0 t1; t0=$(date +%s.%N)
  $CA scan --input $in --index $B/idx/$ix --out-dir $O/$name --config $CFG --text-key text --id-key id \
    --no-split --all-records --workers 32 "$@" > $O/$name.log 2>&1
  t1=$(date +%s.%N)
  echo "$name $(awk "BEGIN{print $t1 - $t0}")" | tee -a $O/timings.txt
}

declare -A BASE=(
  [fineweb]=https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/9bb295ddab0e05d785b879661af7260fed5140fc
  [comma]=https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset/resolve/5afc546db324e7f39f297ba757c9a60547151e7c
  [mixturevitae]=https://huggingface.co/datasets/ontocord/MixtureVitae-v1/resolve/83ca04d9887fcd095fb2bef798d4d03d19a476eb
)
for corpus in fineweb comma mixturevitae; do
  W=$D/$corpus; mkdir -p $W
  if [ ! -f $W/sample.parquet ]; then
    log "sample $corpus"
    if [ $corpus = fineweb ]; then
      $PY $H/vm_corpora/sample_corpus.py parquet $H/vm_corpora/files_$corpus.tsv ${BASE[$corpus]} $W $((N + HOSTS)) 1 | tee -a $O/job.log
    else
      $PY $H/vm_corpora/sample_corpus.py jsonl $H/vm_corpora/files_$corpus.tsv ${BASE[$corpus]} $W $((N + HOSTS)) 1 $PROCS > $O/$corpus.sample.log 2>&1
      tail -1 $O/$corpus.sample.log | tee -a $O/job.log
    fi
    rm -rf $W/dl $W/res
  fi
  cp $W/population.json $O/$corpus.population.json
  $PY - $W $HOSTS <<'PYEOF'
import sys, pyarrow.parquet as pq
w, h = sys.argv[1], int(sys.argv[2])
t = pq.read_table(f"{w}/sample.parquet")
pq.write_table(t.slice(0, h), f"{w}/hosts.parquet", row_group_size=1000)
pq.write_table(t.slice(h), f"{w}/background.parquet", row_group_size=5000)
print("hosts", h, "background", t.num_rows - h)
PYEOF
  $PY $H/vm_corpora/plant_corpus.py $B/idx/E.native.items.text.jsonl $B $W/hosts.parquet $W | tee -a $O/job.log
  cp $W/plant_meta.jsonl $O/$corpus.plant_meta.jsonl
  log "scan $corpus"
  scan $corpus.bg.lex $W/background.parquet E.native "${LEX[@]}" --lexical-min-lcs 0
  $CA scan --input $W/background.parquet --index $B/idx/EQ.native --out-dir $O/$corpus.bg.exact --config $XCFG \
    --text-key text --id-key id --no-split --all-records --workers 32 --exact-channel all > $O/$corpus.bg.exact.log 2>&1
  scan $corpus.plant.ngram $W/plant.parquet E.native
  $CA scan --input $W/plant.parquet --index $B/idx/EQ.native --out-dir $O/$corpus.plant.exact --config $XCFG \
    --text-key text --id-key id --no-split --all-records --workers 32 --exact-channel all > $O/$corpus.plant.exact.log 2>&1
  scan $corpus.plant.lex $W/plant.parquet E.native "${LEX[@]}" --lexical-min-lcs 0
  $PY $H/vm_corpora/pairs_corpus.py $corpus $W/background.parquet $O/$corpus.bg.lex 200 19 $O/$corpus.pairs.jsonl | tee -a $O/job.log
  gcloud storage cp $W/sample.parquet $W/hosts.parquet $W/background.parquet $W/plant.parquet $W/population.json "$GCS/corpora/$corpus/" >> $O/job.log 2>&1
done

# Cost of the default channel on the FineWeb background, alternating, two rounds.
for round in 1 2; do
  scan time.ngram.r$round $D/fineweb/background.parquet E.native
  scan time.lex.r$round $D/fineweb/background.parquet E.native "${LEX[@]}"
done

log done
tar -C $D -czf $D/results.tgz out
touch $D/DONE
