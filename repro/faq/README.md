# FAQ (Factorized Active Querying)

Original: https://github.com/skbwu/efficiently-evaluating-llms (commit 7debecf), `faq_final.py` (FAQ) and `baselines_all.py` (uniform baseline).
Ours: `efficient_eval_bench/methods/faq.py` ("FAQ").
The STATUS.toml entries `faq` and `efficient_eval_statistical` are the same paper (arXiv 2601.20251, same bibtex and code), so this harness covers both.

Target: the fully observed setting of Figure 1, i.e. the FAQ ESS multiplier (width of the uniform CI / width of the FAQ CI, squared) and coverage, released in `logs/final/cleaned/faq_summary.csv`.
For example, mmlu-pro is 4.27 at a 5% budget and 5.06 at 15%, and bbh+gpqa+ifeval+math+musr is 3.60 and 4.25. Coverage is about 0.94-0.95.

## What runs

Data: `data/processed/{dataset}.zip` from the clone (M1 = historical models, M2 = new models, binary, fully observed), the released factor models `factor_models/final/{dataset}/{U,V}_nfobs=None_p=1.0.pt` (K=64), and the tuned hyperparameters `logs/val/best_settings.csv`.
Loading the factor models uses `torch.load(weights_only=True)`.

1. `prepare.py`: unzips M1/M2 and fixes a subset of 200 new models (test) and 100 historical models (used only by our side), with seed 0.
2. `run_orig.py`: executes the original `trial()` functions verbatim, parsed from `faq_final.py` and `baselines_all.py`. The only change is the return line, which also hands back per-model estimates and CI bounds.
   It uses budgets 5% and 15% (2 of the 10 in `faq_final.py:20`), seeds 0-9 (of 100) and the per-budget best hyperparameters, as in `faq_final.py:210-226`.
   On a GPU, every new model is run, as in the paper. On CPU only the 200 test models are run.
3. `run_ours.py`: for each dataset and seed, builds `Data` with the 100 historical models and the 200 test models. Historical models get metric = true label. The new models have no proxy, so their metric is the historical item mean, which makes their columns zero after our centering (`faq.py:35-36`).
   It calls `faq_budgets` with `budget = N_B * n_models`, so every model gets the same N_B labels as the original, and keeps the estimates of the test models.
4. `compare.py`: writes `result.json` and `report.md`.

`SMOKE=1` uses 1,500 items, 30 test models, 50 historical models, a 5% budget and 2 seeds. It is only for checking that the pipeline runs end to end.

Runtime: the original side takes about 15-30 min on one GPU and needs about 10 GB of GPU memory, mostly for the `(models, items, K)` einsum intermediate in `faq_final.py:85`.
On CPU, with the 200 models only, it takes several hours.
Our side takes about 3 ms per model-step: roughly 10 CPU-hours in total, about 1.5 h wall with `FAQ_WORKERS=8` (the default) and about 3 GB RAM per worker.

## Reading the result

- `env_ok`: the original code reproduces the released ESS multiplier within max(5%, 2 sd over seeds) and coverage within 0.02, for both datasets and both budgets. If it is false, the status is `blocked`. The per-seed CI width is also compared with the released `faq_final_logs.csv` (informational; the GPU RNG stream differs).
- `match_method`: RMSE of the accuracy estimate over the same 200 test models, ours vs the original, averaged over seeds, within max(0.0005, 2 SE). Ours returns no CI, so the comparison uses the point estimate. `ESS(mse)` = (RMSE uniform / RMSE method)^2 is the estimate-based analogue of the paper's ESS.
- `reproduced` = every (dataset, budget) matches; `partial` = some match; `mismatch` = none match.

## Expected issues from reading the code

1. Factor model. The original fits a logistic factor model by BCE with weight decay on the historical data, with K=64 for the fully observed setting (`factor_models_final.py:41-53`, `logs/factor_model_selected_settings.csv`), and uses `p = sigmoid(U V^T)` (`faq_final.py:73`).
   Ours takes a rank-5 SVD of the item-mean-centred metric matrix and feeds it through a sigmoid (`faq.py:34-40,65-66`). The item intercept is dropped and linear residuals are read as logits. The SVD factors of a centred matrix have mean zero, so the prior `p_hat` is exactly 0.5 for every item (checked on mmlu-pro: range 0.500-0.500, true item means 0.32 ± 0.26). The control variate `mean(p_hat)` (`faq.py:91`) then carries almost no information. This is likely the largest effect.
2. Prior. The original uses the mean and covariance of the historical U (`faq_final.py:204`). Ours uses the mean and covariance over every model in `data` plus 0.1 I (`faq.py:42-44`). In the benchmark this includes the evaluated models; here their zero columns shrink the prior.
3. Active-learning score. The original uses `log d = log p(1-p) + 2 log|v_j^T Sigma (sum_k p_k(1-p_k) v_k / N)| - log(1 + p(1-p) v^T Sigma v)` with a softmax (`faq_final.py:84-89`). Ours uses `sqrt(v^T Sigma v) * p(1-p)` (`faq.py:73-74`). The two formulas differ.
4. Hyperparameters. The original tunes them per budget. For the fully observed setting the tuned values are beta0=1, rho=0 (no active-learning phase), gamma=0 and tau 0.05/0.25 (`logs/val/best_settings.csv`).
   Ours fixes rho=0.5, a tempering exponent of 0.5 with no beta0/gamma schedule, and tau=0.1 (`faq.py:11-12,81-84`).
5. Same in both: the AIPW estimator `mean_s [mean_j p_j + (z - p_I)/(N q_I)]` (`faq_final.py:117-120,141` vs `faq.py:91,103`), sampling with replacement, the alpha_s schedule, and the Sherman-Morrison covariance and mean updates (`faq_final.py:126-138` vs `faq.py:97-100`).
6. Ours returns no CI or variance (`faq.py:103`), so coverage, the paper's other headline, cannot be compared.
7. Sampling RNG: torch `multinomial` vs numpy `choice`. This is only seed noise.
8. Harness-side: the released factors are `nn.Parameter`s saved on cuda. They are detached after loading, otherwise the in-place updates in `trial()` build an autograd graph. The numbers are unchanged.
