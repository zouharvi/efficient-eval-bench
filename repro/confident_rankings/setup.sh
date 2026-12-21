#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# score data ships with the repo (data/scores.json, plain git file); the paper source is in the parent commit
clone_pinned https://github.com/trismik/continuous-cat orig "${CCAT_COMMIT:-4f2b0bdac0b972ee8cef5da6845465db83f576c7}"

# orig/requirements.txt only gives lower bounds (numpy>=1.21, scipy>=1.7, pandas, tqdm); README uses python 3.11
make_orig_venv numpy==1.26.4 scipy==1.13.1
require_modules numpy scipy efficient_eval_bench
