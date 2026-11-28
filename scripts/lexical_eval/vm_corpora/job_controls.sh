#!/usr/bin/env bash
# On the GCP VM (as run), after job.sh: the positive controls (MATHInstruct, WizardLM-Evol-
# Instruct 143k, FLAN CoT) with the same scans and stratified judge pairs.
# Writes /mnt/d/DONE_CONTROLS or /mnt/d/FAILED_CONTROLS; results in /mnt/d/out_controls.
set -euo pipefail
D=/mnt/d; B=$D/bundle; O=$D/out_controls; H=$D/src/scripts/lexical_eval; mkdir -p $O
trap 'echo "FAILED at line $LINENO" > $D/FAILED_CONTROLS' ERR
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a $O/job.log; }
: "${GCS:?}"
until [ -f $D/DONE ] || [ -f $D/FAILED ]; do sleep 60; done
[ -f $D/DONE ] || { log "main job failed; controls not run"; exit 1; }
CA=$D/venv/bin/corpus-assay; PY=$D/venv/bin/python
CFG=$H/configs/ngram13_min_hits1.yaml; XCFG=$H/configs/exact_all.yaml
LEX=(--lexical-index $D/E.native.lexical --lexical-threshold 0.45 --lexical-min-features 15 --lexical-max-candidates 5 --lexical-min-lcs 0)
for name in mathinstruct wizardlm flancot; do
  W=$D/controls; mkdir -p $W
  log "control $name"
  [ -f $W/$name.parquet ] || $PY $H/vm_corpora/controls.py $H/vm_corpora/files_controls.tsv $name $W | tee -a $O/job.log
  [ -f $O/$name.bg.lex/_FINAL_SUMMARY.json ] || $CA scan --input $W/$name.parquet --index $B/idx/E.native --out-dir $O/$name.bg.lex \
    --config $CFG --text-key text --id-key id --no-split --all-records --workers 32 "${LEX[@]}" > $O/$name.bg.lex.log 2>&1
  [ -f $O/$name.bg.exact/_FINAL_SUMMARY.json ] || $CA scan --input $W/$name.parquet --index $B/idx/EQ.native --out-dir $O/$name.bg.exact \
    --config $XCFG --text-key text --id-key id --no-split --all-records --workers 32 --exact-channel all > $O/$name.bg.exact.log 2>&1
  $PY $H/vm_corpora/pairs_corpus.py $name $W/$name.parquet $O/$name.bg.lex 200 19 $O/$name.pairs.jsonl | tee -a $O/job.log
  gcloud storage cp $W/$name.parquet "$GCS/controls/" >> $O/job.log 2>&1
done
log done
tar -C $D -czf $D/results_controls.tgz out_controls
touch $D/DONE_CONTROLS
