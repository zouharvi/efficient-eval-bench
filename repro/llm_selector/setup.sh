#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# judge and weak-judge outcomes ship with the repo (orig/<dataset>/{judge,weak_judge}.json), nothing to download
clone_pinned https://github.com/RobustML-Lab/llm-selector orig "${LLMSEL_COMMIT:-15faa47dab102d7a92124b13c1838b55524fc2bf}"

# the original ships no requirements file; these versions are our choice
make_orig_venv numpy==1.26.4 scipy==1.13.1 tqdm==4.67.1
require_modules numpy scipy tqdm efficient_eval_bench
"$(orig_python)" -c "import numpy, scipy, tqdm; print('orig side numpy', numpy.__version__, 'scipy', scipy.__version__)"
