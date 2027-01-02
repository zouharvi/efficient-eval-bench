#!/usr/bin/env bash
# uses the active environment's python; override with PYTHON=/path/to/python
# the original side uses orig_venv if setup.sh built it (REPRO_PIN=1)
# LLMSEL_REAL sets the number of realizations (default 1000, SMOKE=1: 10), LLMSEL_WORKERS caps processes
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work
"$(orig_python)" run_orig.py
"$PY" run_ours.py
"$PY" compare.py
