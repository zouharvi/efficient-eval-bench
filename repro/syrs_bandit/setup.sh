#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# score matrices ship with the repo as plain git files (orig/datasets/<name>/model_accuracies_filtered.pkl)
clone_pinned https://github.com/zifanlyu/llm-bandits-sysrs orig "${SYRS_COMMIT:-ed01a431aedb439ac8ba5726b54fbefae5dc6119}"

# requirements.txt is unpinned; bai_algs.py only needs numpy. The pickles were written with numpy 2 (numpy._core paths).
make_orig_venv numpy==2.2.6
require_modules numpy scipy efficient_eval_bench
"$(orig_python)" -c "import numpy; assert int(numpy.__version__.split('.')[0]) >= 2, 'orig pickles need numpy>=2'; print('orig side numpy', numpy.__version__)"
