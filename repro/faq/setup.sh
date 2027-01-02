#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# data, fitted factor models and logs are plain git files (~420 MB clone, no LFS)
clone_pinned https://github.com/skbwu/efficiently-evaluating-llms orig "${FAQ_COMMIT:-7debecf3f8cf1d8181fb3ec50c326d64cbcf5e7e}"

# only the fully observed setting is used: M1.csv (historical models) and M2.csv (new models)
mkdir -p data
for ds in mmlu-pro "bbh+gpqa+ifeval+math+musr"; do
  if [ ! -s "data/$ds/M2.csv" ]; then
    mkdir -p "data/$ds"
    unzip -o -q -j "orig/data/processed/$ds.zip" M1.csv M2.csv -d "data/$ds"
  fi
done

# the original ships no requirements file; these versions are our choice
make_orig_venv torch numpy==1.26.4 pandas==2.2.3 scipy==1.13.1
require_modules numpy scipy sklearn pandas efficient_eval_bench
"$(orig_python)" -c "import torch, pandas, scipy; print('orig side torch', torch.__version__, 'cuda', torch.cuda.is_available())"
