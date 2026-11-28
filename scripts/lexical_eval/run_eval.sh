#!/usr/bin/env bash
# As-run evaluation scans of the lexical candidate channel (see README.md).
#   run_eval.sh baselines <split>          n-gram (E index; ngram 13, min_hits 1) on plant + bg; exact (EQ, all) on plant
#   run_eval.sh sweep <split> <df> <K>     lexical scan (threshold ${THR:-0.2}, up to 50 candidates) on plant + bg
# Environment: WORK (work dir with data/eval and idx/), IDX (dir with E.native and EQ.native),
# CA (corpus-assay executable, default: on PATH), WORKERS, THR.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
S=${WORK:?set WORK to the evaluation work dir}; D=$S/data/eval; R=$S/results; mkdir -p $R
CA=${CA:-corpus-assay}
IDX=${IDX:?set IDX to the directory holding E.native and EQ.native}
CFG=$HERE/configs/ngram13_min_hits1.yaml; XCFG=$HERE/configs/exact_all.yaml
W=${WORKERS:-8}
scan() {  # out input index [extra]
  local out=$1 in=$2 ix=$3; shift 3
  [ -f "$out/_FINAL_SUMMARY.json" ] && return
  "$CA" scan --input "$in" --index "$IDX/$ix" --out-dir "$out" --config "$CFG" --text-key text --no-split \
    --all-records --workers "$W" "$@" > "$out.log" 2>&1
}
case $1 in
  baselines)
    for set in plant bg; do scan $R/$2_$set.ngram $D/$2_$set.parquet E.native; done
    "$CA" scan --input $D/$2_plant.parquet --index $IDX/EQ.native --out-dir $R/$2_plant.exact --config $XCFG \
      --text-key text --no-split --all-records --workers $W --exact-channel all > $R/$2_plant.exact.log 2>&1 || true ;;
  sweep)
    for set in plant bg; do
      scan $R/$2_$set.lex.df$3.k$4${THR:+.t$THR} $D/$2_$set.parquet E.native --lexical-index $S/idx/E.native.lexical.df$3 \
        --lexical-threshold ${THR:-0.2} --lexical-min-features $4 --lexical-max-candidates 50
    done ;;
esac
