#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# set DUELNLG_COMMIT to pin; the commit actually used is recorded in orig.commit
clone_pinned https://github.com/akashkm99/duelnlg orig "${DUELNLG_COMMIT:-e06f344153f52d08b64e2314c391272a2dd11c11}"

# WMT15/16 relative-ranking judgments (scripts/preprocess/wmt1{5,6}.sh); the submitted system outputs are not needed for model-free algorithms
mkdir -p data
for spec in "wmt16 https://data.statmt.org/wmt16/translation-task/wmt16-translation-judgements.zip" "wmt15 https://www.statmt.org/wmt15/translation-judgements.zip"; do
  set -- $spec
  if [ ! -s "data/$1.zip" ]; then
    curl -fL --retry 5 -o "data/$1.zip.part" "$2"
    mv "data/$1.zip.part" "data/$1.zip"
  fi
done
unzip -qo data/wmt16.zip 'wmt16-master/data/wmt16.*-eng.csv' -d data
unzip -qo data/wmt15.zip 'wmt15-master/data/wmt15.*-eng.csv' -d data

# the original's requirements.txt is unpinned and mostly for the model-based metrics; these versions are our choice
make_orig_venv numpy==1.26.4 scipy==1.13.1 pandas==2.2.3 joblib==1.4.2 matplotlib==3.9.2 seaborn==0.13.2
require_modules numpy scipy pandas joblib matplotlib seaborn efficient_eval_bench
"$(orig_python)" -c "import numpy, pandas, joblib, matplotlib, seaborn"
