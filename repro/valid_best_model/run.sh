#!/usr/bin/env bash
# uses the active environment's python; override with PYTHON=/path/to/python
# the original side uses orig_venv if setup.sh built it (REPRO_PIN=1)
# VBM_WORKERS: parallel seeds (default 8, ~1 GB each); SMOKE=1: one setting, 3 seeds, short budget
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1
mkdir -p work
"$(orig_python)" run_orig.py prep
"$(orig_python)" run_orig.py run
"$PY" run_ours.py
"$PY" compare.py
