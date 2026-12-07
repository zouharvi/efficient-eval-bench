#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# set TINYBENCH_COMMIT to pin; the commit actually used is recorded in orig.commit
clone_pinned https://github.com/felipemaiapolo/tinyBenchmarks orig "${TINYBENCH_COMMIT:-}"
ensure_lfs orig tutorials/data/lb.pickle
ensure_lfs orig tutorials/data/irt_model/best_parameters.json

# versions pinned by the original repo; only used with REPRO_PIN=1
make_orig_venv numpy==1.26.4 scikit-learn==1.4.1 scipy
require_modules numpy scipy sklearn efficient_eval_bench
