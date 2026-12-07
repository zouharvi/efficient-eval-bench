#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# set FLUID_COMMIT / FLUID_HF_REV to override; the commits actually used are recorded in *.commit
clone_pinned https://github.com/allenai/fluid-benchmarking orig "${FLUID_COMMIT:-d704b147489dc6b80051b1646561979cf7468f0a}"

# released IRT models and checkpoint responses (Hugging Face dataset allenai/fluid-benchmarking)
HF_REV="${FLUID_HF_REV:-e0a11a3be90972ffaa12c6e63957cfd5be3a3259}"
HF_URL="https://huggingface.co/datasets/allenai/fluid-benchmarking/resolve/$HF_REV"
mkdir -p data/irt_models data/lm_eval_results
for b in arc_challenge gsm8k hellaswag mmlu truthfulqa_mc2 winogrande; do
  [ -s "data/irt_models/$b.csv" ] || curl -fsSL -o "data/irt_models/$b.csv" "$HF_URL/data/irt_models/$b.csv"
done
for lm in amber-7b k2-65b olmo1-7b olmo2-7b pythia-3b pythia-7b; do
  [ -s "data/lm_eval_results/$lm.csv" ] || curl -fsSL -o "data/lm_eval_results/$lm.csv" "$HF_URL/data/lm_eval_results/$lm.csv"
done
[ -s data/open_llm_leaderboard_results.json ] || curl -fsSL -o data/open_llm_leaderboard_results.json "$HF_URL/data/open_llm_leaderboard_results.json"
echo "$HF_REV" > hf_data.commit

# LFS sha256 of the files at revision e0a11a3
if [ "$HF_REV" = e0a11a3be90972ffaa12c6e63957cfd5be3a3259 ]; then
  (cd data && sha256sum -c --quiet) <<'SUMS'
3b59923617dcaf712197c911be88c4e217a93872b57fd2ad750cfca195a20c1e  irt_models/arc_challenge.csv
fa36c499035b7d98a31a8024217c6421d525a41d2e71ab05a54d3d621e877695  irt_models/gsm8k.csv
3028910b401f973a320062923f07c71a8f5f4d480c74eed5f82db9cdc4c54bfa  irt_models/hellaswag.csv
a86a139b9138102aaa804a5b81d1d5cbaed8c8f05644073795dacc2929c9cc06  irt_models/mmlu.csv
385897f4ad000f1666846c342e102cac25480a2e7878bd041141b142ec721631  irt_models/truthfulqa_mc2.csv
8a6491475b2cfe9fd7aaf04eb2848af0bc7e11feda61b175aa92342f6897347d  irt_models/winogrande.csv
0a1cf7c5072ae3426517b15c933918cf435cc10bf794fd25d486939752502cd3  lm_eval_results/amber-7b.csv
4b8afb03a180d5c790ff6209dba7e2045b052aa4129f2bbddad6f03e45ddd731  lm_eval_results/k2-65b.csv
b32cbdb4fb173361370cd2d35545a2498ff383ef70fc65a83fd95180ceab8dfb  lm_eval_results/olmo1-7b.csv
aa666e09142b34f85891ad44b572ce8c50020ac6d245d7d0e421f9e59ac4a135  lm_eval_results/olmo2-7b.csv
dccbfb2ddc9f281fb98434e954e96734d7b1ac3c5368ff4a8838813dabd17dfe  lm_eval_results/pythia-3b.csv
7cc9befb1178009eb6f5a352dbe6b27ea6db98c751f1e729f0c63a1b1e3b1efb  lm_eval_results/pythia-7b.csv
SUMS
fi

# the original pins no versions (pyproject.toml lists numpy, pandas, scipy unpinned); only used with REPRO_PIN=1
make_orig_venv numpy pandas scipy
require_modules numpy scipy pandas efficient_eval_bench
