#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# set EVALBANDIT_COMMIT to override; the commit actually used is recorded in orig.commit
clone_pinned https://github.com/zouharvi/evaluation-bandit orig "${EVALBANDIT_COMMIT:-c74c6f9e771699af1576aba0e576180b1248a5eb}"

# the original has no lock file, only lower bounds (numpy>=2.0, scipy>=1.10); these satisfy them, only used with REPRO_PIN=1
make_orig_venv numpy==2.2.6 scipy==1.15.3 tqdm
require_modules numpy scipy tqdm evaluation_bandit efficient_eval_bench
