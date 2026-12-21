# Confident Rankings (continuous CAT)

Original: https://github.com/trismik/continuous-cat (commit 4f2b0bd), ranker in `src/continuous_cat/`, protocol in `experiments/experiment.py`.
Ours: `efficient_eval_bench/methods/confident_rankings.py`.

Target: Table 2 of arXiv:2601.13885 (the LaTeX is in the parent commit, `git show 4342cb1:experiments/paper.tex`). It reports the adaptive ranker's Kendall tau against the full-data ranking on 9 dataset/metric pairs (5 disjoint hold-out sets of 4 models x 20 seeds). The overall means are 0.73 adaptive, 0.61 random baseline at matched cost, and 88 items per hold-out set.

## What runs

The data is `orig/data/scores.json`, shipped with the repo: 21 models x 4 temperatures, with per-item token counts and model prices. It is plain JSON with no download.

1. `run_orig.py`: `run_dataset_experiment` and `summarize_results` exactly as `experiments/run_all.py` calls them, with the default `ExperimentConfig`. Only `load_data` is cached, because it otherwise re-reads the 33 MB file on every call. For every run it saves the hold-out models, the adaptive/baseline/fixed tau, the items used and the ground-truth ranking.
2. `run_ours.py`: for each original run, builds `Data` from the same 4 hold-out models. `scores` is the temp_0.0 score (what the original ranks), `cost=1`, and the budget is the original run's total item count. Our ranking is by `model_estimate`, and tau is computed against the original's ground-truth ranking with the original's formula. Two metric variants:
   - `temps` (used for `match_method`): the metric is the mean over temps 0.4/0.7/1.0 of the same model. The calibration then sees no eval-temp responses, which is the closest we can get to the original's held-in calibration.
   - `self` (informational): metric = score, as the benchmark uses when the metric equals the paid score.
   Items missing a temp_0.0 score for one of the 4 models are dropped (at most 5 per dataset). The original scores them as 0.5 inside the ranker.
3. `run_hybrid.py`: the original ranker loop with only `calibrate` swapped. This splits the gap into steps:
   - `orig_calib_temps`: the original `calibrate()` on our input (eval models, temps 0.4/0.7/1.0) instead of held-in models x 4 temps.
   - `ours_calib_temps`: our calibration (transcribed from `confident_rankings.py:39-50`) on the same input, with the same item filter.
   The remaining difference to `ours` is the selection/estimation loop.
4. `compare.py`: writes `result.json` and `report.md`.

`SMOKE=1` runs 2 datasets x 2 hold-out sets x 2 seeds (about 25 s). The full run is 9 x 5 x 20 = 900 runs, once for the original and twice for the hybrids. On a laptop core one dataset takes about 9 min per pass (the original's pure-python calibration and deep copies), so expect about 4 h in total. Memory stays under 1 GB, and no GPU is needed.

## Reading the result

- `env_ok`: the original's overall adaptive tau is within max(0.02, 2 SE over runs) of 0.73, and its mean items are within 10% of 88. Per-dataset `env_ok` (tol max(0.02, 2 SE)) is reported but does not gate. If `env_ok` is false, the status is `blocked`.
- `match_method`: ours minus the original's adaptive tau, paired per run, averaged over all runs. tol = max(0.03, 2 SE). Per dataset, the same test is applied with that dataset's SE.
- `reproduced` = overall match and every dataset matches. `partial` = overall match, or at least half the datasets match. `mismatch` otherwise.
- With 4 models, tau moves in steps of 1/3. A per-run sd of 0.2-0.4 is normal (the paper reports the same), so per-dataset SEs are around 0.03-0.05.

## Expected issues from reading the code

1. Calibration data. The original uses the 17 held-in models x 4 temps (`experiment.py:207-221`, `config.py:27-30`). Ours uses the metric of the evaluated models themselves (`confident_rankings.py:31,38`). This is intentional under our data design. The hybrid `orig_calib_temps` isolates it.
2. Difficulty scale. The original min-max stretches the per-item means to [0.001, 0.999] before `b = logit(1 - p)` (`difficulty.py:457-463`). Ours normalises globally over all observations and then averages (`confident_rankings.py:39-40`), so our b are compressed towards the median. The noise k uses the same moment formula on both sides (`difficulty.py:227`, `confident_rankings.py:43`). The original's abilities and k use the global min/max of individual observations at all temps.
3. Ability update. The original uses a one-step Normal approximation (Newton step plus precision-weighted mean, `cat.py:226-238`) from the prior SE of 5, with theta starting at the median b (`cat.py:287`). Ours uses a 601-point grid posterior with a N(median b, 25) prior (`confident_rankings.py:55-57,75-82`) and SE = 1/sqrt(sum I) at the final theta with no prior term.
4. Item selection. The original uses MFI within a window of +-1.33 SE that doubles when empty, with jitter on b (`cat.py:148-185`). Ours takes the argmax information over the whole pool (`confident_rankings.py:84-90`). Ours has no RNG at all: `seed` is unused.
5. Warm-up. The original gives each model 10 items adaptively, one model at a time (`ranker.py:271-300`). Ours gives the same 10 maximum-information items at the prior to every model (`confident_rankings.py:93-97`).
6. Stopping rule. The original's pair is uncertain while P is in [0.025, 0.975], two-sided (`ranker.py:118-119`). Ours uses (0.05, 0.95) (`confident_rankings.py:109-110`), so ours stops earlier at the same `confidence`.
7. Model choice. The original picks the single model with max SE^2/((n+1) relative cost) per step (`ranker.py:362`). Ours takes a batch of up to max(10, min(100, n/2)) models per step (`confident_rankings.py:120-124`), which means all uncertain models with 4 models. Prices are absent in our interface (cost=1), so the budget is items, not dollars (`experiment.py:243`, `ranker.py:332`).
8. Score normalisation. The original maps paid scores with the global min/max of all hold-out temp_0.0 scores (`data_loader.py:240-273`), which uses unseen items. Ours uses the range seen in warm-up (`confident_rankings.py:99`), so later scores can clip at eps/1-eps.
9. Output. The original ranks by theta (`ranker.py:96`). Ours returns per-item predictions with the observed scores substituted (`confident_rankings.py:138-140`), so the ranking is by the mean of that mix, which is not always monotone in theta.
10. Cap. The original caps a model at len(items)//2 items (`ranker.py:240`). Ours caps at n_items. This is not reached at these budgets.
