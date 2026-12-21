#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# score matrices ship with the repo (data/scores/*.jbl, plain git files)
clone_pinned https://github.com/sambowyer/mrmr_eval orig "${FSR_COMMIT:-a73a0fbb26a81919708704f3929b278926a9aeba}"

# versions from orig/uv.lock; torch is stubbed in run_orig.py (only seeded by benchpred.base)
make_orig_venv numpy==1.26.4 scipy==1.15.3 scikit-learn==1.7.2 joblib==1.5.3 tqdm==4.67.3
require_modules numpy scipy sklearn joblib efficient_eval_bench
"$(orig_python)" -c "import numpy, scipy, sklearn, joblib, tqdm; print('orig side', numpy.__version__, scipy.__version__, sklearn.__version__)"
