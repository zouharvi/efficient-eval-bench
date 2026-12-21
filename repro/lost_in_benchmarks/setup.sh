#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# the response matrices (data/*.csv) and released outputs (results/*.csv) are plain git files in the original repo
clone_pinned https://github.com/Joe-Hall-Lee/PSN-IRT orig "${PSNIRT_COMMIT:-5cae95aced079ea510dc97f33d5e773121ee8812}"

# the original ships no requirements file; these versions are our choice
make_orig_venv torch==2.5.1 numpy==1.26.4 pandas==2.2.3 scikit-learn==1.5.2 scipy==1.13.1 tqdm==4.67.1
require_modules numpy scipy pandas sklearn torch tqdm efficient_eval_bench
