#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# set S2E_COMMIT to override; the commit actually used is recorded in orig.commit
clone_pinned https://github.com/zouharvi/subset2evaluate orig "${S2E_COMMIT:-a5ce15ffebfc54a6d8c14c42d66f97618b6f9bc0}"

# WMT data, where the original loader expects it (orig/subset2evaluate/utils.py:127-142);
# S2E_MTME_DIR=/path/to/mt-metrics-eval-v2 reuses an existing copy instead of downloading ~1GB
MTME=orig/data/mt-metrics-eval-v2
if [ ! -e "$MTME" ]; then
  mkdir -p orig/data
  if [ -n "${S2E_MTME_DIR:-}" ]; then
    ln -s "$S2E_MTME_DIR" "$MTME"
  else
    curl -fL --retry 3 -o orig/data/mt-metrics-eval-v2.tgz https://data.statmt.org/wmt26/mt-metrics-eval-v2.tgz
    tar -xzf orig/data/mt-metrics-eval-v2.tgz -C orig/data
    rm orig/data/mt-metrics-eval-v2.tgz
  fi
fi
[ -d "$MTME/wmt23" ] || { echo "missing $MTME/wmt23"; exit 1; }

# the original has no pins; these are contemporary with the README table (Jan 2025).
# the PyPI wheel only provides package metadata (load_data_wmt calls importlib.metadata.version); the code is imported from orig/
make_orig_venv numpy==2.2.3 scipy==1.15.2 --no-deps subset2evaluate==1.0.27
require_modules numpy scipy subset2evaluate efficient_eval_bench
