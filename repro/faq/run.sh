#!/usr/bin/env bash
# uses the active environment's python; override with PYTHON=/path/to/python
# the original side uses orig_venv if setup.sh built it (REPRO_PIN=1); it uses cuda when available, as faq_final.py does
# SMOKE=1 shrinks the run; FAQ_WORKERS caps parallel processes on our side
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh
PY="${PYTHON:-python}"
mkdir -p work
"$PY" prepare.py
"$(orig_python)" run_orig.py
"$PY" run_ours.py
"$PY" compare.py
