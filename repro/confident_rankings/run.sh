#!/usr/bin/env bash
# uses the active environment's python; override with PYTHON=/path/to/python
# the original side uses orig_venv if setup.sh built it (REPRO_PIN=1)
# SMOKE=1 runs 2 datasets x 2 holdout sets x 2 seeds
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work
"$(orig_python)" run_orig.py
"$PY" run_ours.py
"$(orig_python)" run_hybrid.py
"$PY" compare.py
