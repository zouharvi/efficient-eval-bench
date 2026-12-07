#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# HF Space with the Arena-Lite code (varco_arena/); only .py files are used, images are LFS and skipped
export GIT_LFS_SKIP_SMUDGE=1
clone_pinned https://huggingface.co/spaces/NCSOFT/ArenaLite orig "${ARENA_LITE_COMMIT:-d41e2918181aa662ec36955e8ac85cea38934d43}"

# Arena-Hard-Auto v0.1 judgments (gpt-4-1106-preview judge vs gpt-4-0314 baseline), pinned dataset revision
REV="${ARENA_HARD_REV:-15f3746e21432264ce9b453999bde4f3c946d2e6}"
HF="https://huggingface.co/datasets/lmarena-ai/arena-hard-auto/resolve/$REV/data/arena-hard-v0.1/model_judgment/gpt-4-1106-preview"
mkdir -p data
echo "$REV" > data/arena_hard.rev
for m in $(cat models.txt); do
  if [ ! -s "data/$m.jsonl" ]; then
    curl -fsSL --retry 5 -o "data/$m.jsonl.part" "$HF/$m.jsonl"
    mv "data/$m.jsonl.part" "data/$m.jsonl"
  fi
done

# the original ships requirements.txt without pins; only numpy/pandas/sklearn are needed for tournament.py/match.py/elo.py
make_orig_venv numpy==1.26.4 pandas==2.2.3 scikit-learn==1.5.2
require_modules numpy scipy pandas sklearn efficient_eval_bench
"$(orig_python)" -c "import numpy, pandas, sklearn; print('orig side', numpy.__version__, pandas.__version__, sklearn.__version__)"
