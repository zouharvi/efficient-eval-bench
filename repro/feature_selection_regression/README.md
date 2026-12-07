# Feature selection + regression (mRMR)

Original: https://github.com/sambowyer/mrmr_eval (commit a73a0fb), `benchpred/mrmr.py`, protocol in `method_runner.py`.
Ours: `efficient_eval_bench/methods/feature_selection_regression.py` (`MRMRPred`, `feature_selection_regression_budgets`).

Target: arXiv:2605.25773 appendix L, "In-distribution" rows of Table 3 (Agg-MAE, %) and Table 4 (Kendall tau):
10% coreset, M=30 source models, 7 OpenLLM datasets, 5 seeds.
mRMR++ (MIQ, k=5, kernel ridge d=2) 1.5373 / 0.8351, mRMR+ (ridge) 1.7922 / 0.8227, Random 2.8035 / 0.7698.
The main-text results are only in figures. Also checked exactly: `tutorial.ipynb` cell 16 (arc_challenge, 5%, seed 0, `mrmr5_MIQ_y`: coreset prefix and MAE 0.0268 / RMSE 0.0332).

## What runs

Data: `orig/data/scores/*.jbl`, shipped with the repo. They are pickles; `run_orig.py` loads them with an unpickler restricted to numpy arrays.
With `REPRO_PIN=1` the original side runs in `orig_venv` with the versions in `orig/uv.lock`. `torch` is stubbed when missing (only seeded).

1. `run_orig.py`: imports `benchpred.mrmr` and `benchpred.random` without the package `__init__` (which imports pyro, kmedoids, pygam, ...).
   The binned split (`method_runner.py:208-265`) and the trial (`method_runner.py:408-462`) are transcribed. Data as `data_loader.py:33` (float32, no filtering).
   Methods from `main.py` DEFAULT_METHODS: `mrmr5_MIQ_y` (mRMR+), `kmrmr5_MIQ_y` (mRMR++), `random_sampling`.
   Also a synthetic continuous matrix (100 models x 400 items, 30 source models, coreset 40), on which the original uses its KSG+LNC estimator (`mrmr8_MIQ_y`, k=8 as in appendix F).
2. `run_ours.py`, on the same splits:
   - class level: `MRMRPred(method="miq", regressor="ridge" | "kernel_ridge")` fit on the source models, predicting the target models (float64, as the benchmark wrapper casts every matrix).
   - the same on the original's float32 input (selection check), and our regressor on the original's coreset (regressor check).
   - wrapper: `feature_selection_regression_budgets` on the source models with metric = score; must equal the class-level run.
   - benchmark setting (informational): one wrapper call on all models with metric = score (in-sample: target models are part of the selection and the regression).
3. `compare.py`: writes `result.json` and `report.md`.

`SMOKE=1` runs arc_challenge and ifeval with 2 seeds (status gets a `smoke` prefix). Full run: ~2 min for the original side, ~30 min for ours on a laptop (the benchmark-setting call on mmlu_pro, 448 x 12k, dominates), ~2.2 GB peak RAM. CPU only, BLAS threads set to 1, `FSR_WORKERS` (default 8) caps parallel datasets on our side.

## Reading the result

- `env_ok`: original Agg-MAE within max(5% relative, paper CI, 2 sd over seeds) and tau within max(0.02, paper CI, 2 sd) of the paper, for mRMR+ and mRMR++. Lenient because paper and EC2 use different machines and library versions. Random is reported but not part of `env_ok`. If false, status is `blocked`.
- `notebook_ok`: informational, exact replay of the tutorial notebook output.
- `match_method`: ours (float64) vs orig, Agg-MAE within max(0.05 pp, 2 SE of the paired per-seed difference) and tau within max(0.005, 2 SE), both regressors.
- `match_selection` / `match_regressor` / `match_wrapper`: components, see above.
- `match_continuous`: synthetic continuous data, ours vs orig MAE within max(5% relative, 2 SE of the paired difference).
- `reproduced` = `match_method` and `match_continuous`; `partial` = one; `mismatch` = neither.
- Tau is computed on source + target models concatenated, as `method_runner.py:451-462` does; test-only tau is reported as well.

## Expected issues from reading the code

1. Binary path identical: Ross relevance (`mrmr.py:143-189` vs `feature_selection_regression.py:149-191`), discrete MI redundancy, MIQ greedy loop, RidgeCV / LOO KernelRidge alpha grids. `KDTree` vs `cKDTree` is the same implementation in current scipy.
2. Input dtype: the original casts scores to float32 (`data_loader.py:33`), our wrapper to float64 (`feature_selection_regression.py:394-401`). The Ross estimator's neighbour counts (radius `max_dist - 1e-15`, `mrmr.py:183`) are sensitive to the last bits of the per-model mean, so the greedy order can diverge after a few picks. Same algorithm, small effect on MAE.
3. Continuous path differs: the original uses KSG + PCA local nonuniformity correction with k neighbours (`mrmr.py:202-280`); ours uses the Gaussian-copula proxy -0.5 log(1 - rho^2) and ignores `continuous_mi_k` and `alpha` (`feature_selection_regression.py:204-229`), despite the docstring. Not exercised by the binary benchmarks in the paper's Table 3.
4. Defaults: our wrapper defaults to MIQ + kernel ridge + k=5, i.e. mRMR++ (`feature_selection_regression.py:408-412`); the class defaults to MID + ridge (`:30-31`). The original's default `mi_k` is 3 (`mrmr.py:29`), the paper uses k=5 for binary data.
5. Wrapper protocol (intentional metric access): selection and the regressor use the metric of every model in `data`, including the evaluated ones; the regressor is trained on metric columns and applied to true-score columns (`feature_selection_regression.py:445,454-455`). With metric = score this is in-sample.
6. Coreset size: ours `budget // n_models`, clipped to `[1, n_items]` (`:436`), no error when the coreset covers the benchmark; the original raises for `coreset_size <= 1` or `>= num_data` (`mrmr.py:372-375`).
