#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# data (Chatbot/PPE battle logs and their m-ELO ground truth) is shipped in orig/data, no download
clone_pinned https://github.com/Liuz-rui/Adaptive-Arena orig "${ADAARENA_COMMIT:-1fb1517015885dfa8bef2d8e7c121ce97bb144f1}"

# orig/requirements.txt pins torch==2.1.1+cu121 (no python 3.12 wheels); closest CPU build that has them
make_orig_venv --extra-index-url https://download.pytorch.org/whl/cpu torch==2.2.2 numpy==1.26.2 pandas==2.1.3
require_modules numpy scipy pandas torch efficient_eval_bench
"$(orig_python)" -c "import torch, pandas; print('orig side torch', torch.__version__, 'pandas', pandas.__version__)"
