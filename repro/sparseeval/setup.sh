#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# set SPARSEEVAL_COMMIT to pin; the commit actually used is recorded in orig.commit
clone_pinned https://github.com/taolinzhang/SparseEval orig "${SPARSEEVAL_COMMIT:-0b1030694a6ecfd67e4eea91368d15ffb2b1b69d}"

# released score matrices (models x items, float32), ~620 MB in total
HF=https://huggingface.co/datasets/iridescentttt/SparseEval_preprocess_data/resolve/main
mkdir -p data
for ds in ${SPARSEEVAL_DATASETS:-arc gsm8k hellaswag mmlu truthfulqa winogrande}; do
  if [ ! -s "data/$ds.pt" ] || [ "$(wc -c < "data/$ds.pt")" -lt 1000000 ]; then
    curl -fL --retry 5 -o "data/$ds.pt.part" "$HF/$ds.pt"
    mv "data/$ds.pt.part" "data/$ds.pt"
  fi
done

# the original ships no requirements file; these versions are our choice (CPU torch)
make_orig_venv --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.5.1 numpy==1.26.4 scikit-learn==1.5.2 scipy==1.13.1 tqdm==4.67.1 matplotlib==3.9.2
require_modules numpy scipy sklearn efficient_eval_bench
"$(orig_python)" -c "import torch, sklearn, scipy, tqdm, matplotlib; print('orig side torch', torch.__version__)"
