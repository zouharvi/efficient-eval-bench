#!/usr/bin/env bash
# uses the active environment's python; override with PYTHON=/path/to/python
# the original side uses orig_venv if setup.sh built it (REPRO_PIN=1)
# THREADS per dataset process (default 5; 6 datasets run in parallel)
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh
PY="${PYTHON:-python}"
OPY="$(orig_python)"
DATASETS=(${SPARSEEVAL_DATASETS:-arc gsm8k hellaswag mmlu truthfulqa winogrande})
export THREADS="${THREADS:-5}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
export TQDM_DISABLE=1 MPLBACKEND=Agg
mkdir -p work

parallel() {
  local pids=() ds
  for ds in "${DATASETS[@]}"; do
    "$@" "$ds" > "work/${2%.py}_${3}_$ds.log" 2>&1 &
    pids+=($!)
  done
  local rc=0 p
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ "$rc" = 0 ] || { tail -n 30 work/*.log; exit 1; }
}

for ds in "${DATASETS[@]}"; do "$OPY" run_orig.py prepare "$ds"; done
parallel "$PY" run_ours.py select
parallel "$OPY" run_orig.py run
parallel "$PY" run_ours.py cross
"$PY" compare.py "${DATASETS[@]}"
