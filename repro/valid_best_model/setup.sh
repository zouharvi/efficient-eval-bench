#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

clone_pinned https://github.com/elad-tolo/pulse-llm-eval orig "${VBM_COMMIT:-d9a01db4a53de2068c7bd9fc2fee7c087f923cee}"

# score matrices from skbwu/efficiently-evaluating-llms at the commit the paper cites (App. C);
# M1 = older half of the models (train side), M2 = newer half (test pool), as in the orig README
SRC=https://raw.githubusercontent.com/skbwu/efficiently-evaluating-llms/857ee18607bd9c84e90431ce0b8f36fc3f72ae68/data/processed
mkdir -p data
for pair in "bbh:bbh+gpqa+ifeval+math+musr" "MMLU:mmlu-pro"; do
  fam=${pair%%:*} zip=${pair#*:}
  if [ ! -s "data/$fam/test.csv" ]; then
    if [ ! -s "data/$zip.zip" ]; then
      curl -fL --retry 5 -o "data/$zip.zip.part" "$SRC/$zip.zip"
      mv "data/$zip.zip.part" "data/$zip.zip"
    fi
    mkdir -p "data/$fam"
    unzip -oq "data/$zip.zip" M1.csv M2.csv -d "data/$fam"
    mv "data/$fam/M1.csv" "data/$fam/train.csv"
    mv "data/$fam/M2.csv" "data/$fam/test.csv"
  fi
done

# the original pins nothing (requirements.txt: numpy pandas torch>=2.0 matplotlib tqdm); these versions are our choice
make_orig_venv --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.5.1 numpy==1.26.4 pandas==2.2.3 tqdm==4.67.1 scikit-learn==1.5.2
require_modules numpy pandas torch tqdm sklearn efficient_eval_bench
