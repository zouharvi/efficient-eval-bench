# Misses the Mark (AIPW)

Original: https://github.com/socialfoundations/benchmark-prediction (commit 5b7a23e), `benchpred/aipw.py`, protocol in `main.py`.
Ours: `efficient_eval_bench/methods/misses_the_mark.py` ("Misses the Mark (AIPW)").

Target: Table 1 of arXiv:2506.07673v2, n=50 core-set, estimation gap averaged over the 19 benchmarks and 100 trials:
AIPW 3.2 (interpolation) / 4.0 (extrapolation), Random-Sampling 4.8 / 4.6 (in %).
Per-benchmark numbers are only in figures, so the check uses the averages.

## What runs

Data: the released score matrices `orig/data/scores/*.jbl` (plain git files, no download). Loading them unpickles files from the original repo.
With `REPRO_PIN=1` the original side runs in `orig_venv` (`numpy==1.26.4` as pinned, needs python <= 3.12; sklearn and joblib unpinned, as in the original).
`torch` is stubbed when missing: `base.set_random_seed` only seeds it, and AIPW/Random-Sampling never use it.

1. `run_orig.py`: imports `AIPWPred` and `RandomSampling` from `orig/benchpred` (the package `__init__` is skipped because it imports every method).
   `get_scores` (`data_utils.py:74-88`) and the model split (`main.py:35-46`) are transcribed. 19 datasets x 2 splits x seeds 0..99.
   Writes score matrices and per-seed source/target/coreset/estimates to `work/`.
2. `run_ours.py`: for each dataset, split and seed, builds `Data` with the source and target models; `scores` are the true scores,
   `scores_metrics["metric"]` is the true score for source models and 0 for target models. Ridge's intercept removes a constant column,
   so the features are exactly the original's (source models' full scores). Three runs:
   - `patched`: `np.random.default_rng` is replaced during the call so our function uses the original's coreset (component differential).
   - `native`: our own coreset RNG (`default_rng(seed).choice`), the end-to-end comparison.
   - `selfmetric` (first 10 seeds): metric = true score for every model, which is what our interface does when the metric equals the score.
3. `compare.py`: writes `result.json` and `report.md`.

Runtime: original side ~10-20 min (19 processes). Our side is dominated by building/reading the dict-based `Data`
(mmlu_pro 12k items x ~445 models, imagenet 50k items) and fitting a Ridge for every model, source models included: roughly 1 h wall
with `MTM_WORKERS=8` (default), peak ~3 GB per large dataset. CPU only, BLAS threads set to 1.

## Reading the result

- `env_ok`: the original code on the released data reproduces Table 1 (AIPW and Random, both splits) within 0.15 pp. If false, status is `blocked`.
- `match_estimator`: same coreset, same features: max |ours - orig| per target model <= 1e-4 (float32 vs float64 Ridge). Tests the estimator in isolation.
- `match_method`: benchmark-averaged gap, ours with own RNG vs orig, tol = max(0.001, 2 x SE of the difference over the 100 seeds). Both splits must pass.
- `reproduced` = both match; `partial` = one; `mismatch` = neither.
- `selfmetric` is informational: it shows how far the benchmark setting (features = metric of all models, including the target) is from the original.

## Expected issues from reading the code

1. Regression features (intentional adaptation, largest effect outside this harness). Original: source models' true scores, item-wise (`aipw.py:45-47`, fit on `full_scores[source_models]`, `main.py:69-79`). Ours: `scores_metrics[m][metric]` of every model in `data`, including the target model itself (`misses_the_mark.py:25,30,49-50`). There is no source/target split; when the metric is close to the score, the target's own column predicts its unseen items and the gap shrinks well below the paper's. The harness reconstructs the original features via a zeroed target metric.
2. Only the first metric key is used (`misses_the_mark.py:25`); other metrics are ignored. Unclear.
3. Coreset RNG: `np.random.seed(seed); permutation[:n]` (`aipw.py:22-26`) vs `default_rng(seed).choice(..., replace=False)` (`misses_the_mark.py:23,41`). Same distribution, different draws; only seed noise in `match_method`.
4. Budget: ours sets n = budget // n_models (`misses_the_mark.py:35`) and returns full scores when n >= n_items (`:37-39`); the original asserts n < n_items (`aipw.py:20`). Not exercised here.
5. Estimator: identical, Ridge(alpha=10) with intercept, `mean(y) + (mean(pred_rest) - mean(pred_core)) / (1 + n/N)` (`aipw.py:49-58` vs `misses_the_mark.py:56-63`). Ours computes in float64, the original in float32.
6. Ours fits a Ridge for every model in `data` (`misses_the_mark.py:53`), source models included; cost only.
