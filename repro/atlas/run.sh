#!/usr/bin/env bash
# uses the active environment's python; override with PYTHON=/path/to/python
# the original side (numpy transcription of the R code) uses orig_venv if setup.sh built it (REPRO_PIN=1)
# ATLAS_BENCHMARKS: benchmarks to run; ATLAS_OWN_FIT: those that also get our 2PL fit on the training models
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh
PY="${PYTHON:-python}"
OPY="$(orig_python)"
BENCHMARKS=(${ATLAS_BENCHMARKS:-arc gsm8k hellaswag truthfulqa winogrande})
OWN_FIT=" ${ATLAS_OWN_FIT:-arc gsm8k truthfulqa winogrande} "
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work

"$OPY" run_orig.py --extract-only
pids=()
for b in "${BENCHMARKS[@]}"; do
  flag=""
  [[ "$OWN_FIT" == *" $b "* ]] && flag="--own-fit"
  ( "$OPY" run_orig.py "$b" && "$PY" run_ours.py "$b" $flag ) > "work/$b.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ "$rc" = 0 ] || tail -n 30 work/*.log
"$PY" compare.py
exit "$rc"
