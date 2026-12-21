#!/usr/bin/env bash
# uses the active environment's python; override with PYTHON=/path/to/python
# the original side uses orig_venv if setup.sh built it (REPRO_PIN=1)
# optional args, passed to both sides: --max-seeds N (smoke test), --workers N
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh
PY="${PYTHON:-python}"
mkdir -p work
"$(orig_python)" run_orig.py "$@"
"$PY" run_ours.py "$@"
"$PY" compare.py
