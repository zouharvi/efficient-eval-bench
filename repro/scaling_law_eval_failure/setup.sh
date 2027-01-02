#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# set SLEF_COMMIT to pin; the commit actually used is recorded in orig.commit
clone_pinned https://github.com/testofschool/evaluation-failure-scaling-law orig "${SLEF_COMMIT:-b8b27dfe39b7cfe87473ceee861a2a219c1d29ce}"

# no data download: the grid sweep simulates its own data; committed outputs/*.csv are the reference
# versions from the README's measurement environment; requirements.txt only gives lower bounds
make_orig_venv numpy==2.2.6 scipy==1.15.3
require_modules numpy scipy efficient_eval_bench
