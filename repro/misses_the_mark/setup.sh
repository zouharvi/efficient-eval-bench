#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# score matrices are plain git files (data/scores/*.jbl), no LFS
clone_pinned https://github.com/socialfoundations/benchmark-prediction orig "${MTM_COMMIT:-5b7a23e32ee738c69b4c408cb9746429a7fd0043}"

# numpy is pinned by orig/requirement.txt (needs python <= 3.12); sklearn is unpinned there. torch is stubbed in run_orig.py.
make_orig_venv numpy==1.26.4 scikit-learn joblib
require_modules numpy sklearn joblib efficient_eval_bench
