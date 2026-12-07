#!/usr/bin/env bash
# uses the active environment's python; override with PYTHON=/path/to/python
# the original side uses orig_venv if setup.sh built it (REPRO_PIN=1)
# SMOKE=1 shrinks everything (1500 items, 2 epochs, 1-2 seeds) to test the pipeline
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh
PY="${PYTHON:-python}"
export TQDM_DISABLE=1
mkdir -p work
"$(orig_python)" run_orig.py
"$PY" run_ours.py
"$PY" compare.py
