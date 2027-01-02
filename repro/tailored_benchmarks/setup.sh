#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# score matrices ship in orig/BenchmarkDatasets (plain git files); set TB_COMMIT to pin another commit
clone_pinned https://github.com/marvelcell/TailoredBench orig "${TB_COMMIT:-e33061ea6e20ffe7736f2ecd68cf5728e0f27b15}"

# the original ships a modified scikit-learn-extra (CLARA with a fixed G-set); requirements.txt only pins numpy
make_orig_venv numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.2 joblib packaging Cython==3.0.11 setuptools
PYTHON="$(orig_python)" require_modules numpy scipy sklearn joblib packaging Cython setuptools
require_modules numpy scipy sklearn efficient_eval_bench

# compile the modified Cython helpers in place for this interpreter (nothing is installed)
check_helper() { "$(orig_python)" -c "import sys; sys.path.insert(0, 'orig/scikit-learn-extra'); from sklearn_extra.cluster import CLARA; print('sklearn_extra ok')"; }
if ! check_helper 2>/dev/null; then
  (cd orig/scikit-learn-extra && "$(orig_python)" setup.py build_ext --inplace > ../../build_ext.log 2>&1) || { tail -30 build_ext.log; exit 1; }
  check_helper
fi
