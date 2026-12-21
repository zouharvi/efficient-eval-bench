# ATLAS

Original: https://github.com/Peiyu-Georgia-Li/ATLAS (R: `mirt`, `catR`), `scripts/01`–`05`, released item parameters, response matrices (`data/data.zip`) and per-model item sequences (`<bm>/atlas_<bm>_random/selected_items.zip`).
Ours: `efficient_eval_bench/methods/atlas.py` ("ATLAS (CAT)"), with `_fit_2pl_irt` and `_irt_predict` from `efficient_eval_bench/methods/irt_chatbots.py`.

Target: p-IRT accuracy MAE on the test models, printed in `summary_pirt_mae_sd_se.csv` for SE stop 0.1 / 0.2 / 0.3, e.g. TruthfulQA 0.02292 / 0.02356 / 0.02303, ARC 0.03233 / 0.03357 / 0.03431, HellaSwag 0.02038 / 0.02058 / 0.02087.

## What runs

R is not part of the environment, so the original side is a numpy transcription of `03_atlas_cat.r` + the catR functions it calls (`eapEst`, `semTheta` "BM", `nextItem` MFI with `randomesque=5`) and of `04_pirt_accuracy.r`. Line references are in the header of `run_orig.py`. The transcription is checked against the R run's released outputs, not trusted.
Runs all five benchmarks in parallel, one process each. Expected wall time 1–1.5 h on a 32-core box (dominated by our 2PL fits), a few GB of RAM, no GPU, no network after setup.

1. `run_orig.py <bm>`:
   - `released`: p-IRT (04) on the released R item sequences → MAE against `actual_accuracy.csv`. Also replays the EAP estimate and SE at every step of every released sequence and checks that each chosen item is in our MFI top-5 at the previous θ.
   - `transcribed`: our transcription of the CAT, 5 seeds, all test models. SE 0.1/0.2/0.3 and a fixed 30-item run are prefixes of one run (same RNG stream, only the stopping rule differs).
2. `run_ours.py <bm>`, on the test responses restricted to the original's item bank:
   - `estimator_on_released`: our `_irt_predict` on the R run's released items, with the original (a, b), raw and clipped like `atlas.py:28-29`.
   - `orig_params`: our `atlas_budgets` with `_fit_2pl_irt` replaced by the original's calibrated (a, b). Tests our selection + estimator.
   - `own_fit_train` (`--own-fit`): our `_fit_2pl_irt` on the original's training models (binarized as in `atlas.py:24-25`), then our CAT on the test models. This is the original protocol with our code throughout.
   - `full_test`: `atlas_budgets` unmodified, as the benchmark calls it: 2PL fitted on the test models themselves, metric = the response (an oracle metric).
   - L-BFGS-B diagnostics (nit, nfev, objective before/after) are recorded by wrapping `scipy.optimize.minimize`; selected items by wrapping `_irt_predict`.
3. `compare.py`: `result.json`, `report.md`.

`ATLAS_BENCHMARKS` limits the benchmarks; `ATLAS_OWN_FIT` (default all but HellaSwag, whose 3.5k×5.6k training fit would take several hours) picks where `own_fit_train` runs.

## Reading the result

- `env_ok`: p-IRT on the released sequences reproduces the printed MAE within 1e-6, and the recomputed actual accuracy equals `actual_accuracy.csv`. False = data/parsing problem; nothing else is trustworthy.
- `transcription_ok`: replayed θ and SE match the released R values within 1e-4 and ≥99% of released choices are in our top-5. `orig_cat_ok`: transcribed MAE matches the released R MAE within max(0.005, 2·seed sd). If these fail, the `orig_transcribed` reference is wrong, not ours.
- `match_estimator`: our estimator on the original's items and parameters vs the original p-IRT (tol 0.005). Isolates 2PL-vs-3PL, MAP-vs-EAP and the clip.
- `match_components`: ours with the original's parameters at 30 items vs the transcribed original at 30 items, tol max(0.005, 2·seed sd).
- `match_method` (headline): `own_fit_train` at 30 items vs the same reference. Fixed 30 items because our interface has no SE stopping; SE 0.2/0.3 runs are ~30 items anyway, see `n_items_mean`.
- `full_test` is a different protocol (calibration on the evaluated models), informational only.
- Jaccard columns: our 30 items vs the original's, next to the original seed-vs-seed overlap (randomesque makes that < 1).
- Status: `blocked` if not `env_ok`, `reproduced` if all `match_method`, `partial` if some, or if all `match_components` hold, else `mismatch`.

## Expected issues from reading the code

Ranked by likely effect on MAE / τ.

1. **`_fit_2pl_irt` barely optimizes (likely bug).** It is a joint MLE over 2·items + models parameters with a finite-difference gradient (`irt_chatbots.py:30`, no `jac`). SciPy's L-BFGS-B counts the finite-difference evaluations against the default `maxfun=15000` (`scipy/optimize/_lbfgsb_py.py`, `sf.nfev > maxfun`), so with more than ~2,000 parameters it stops after one or two gradient steps, close to the starting point a=1, b=−logit(p̄). This also makes the fit slow (~15k objective evaluations). Affects ATLAS, IRT Chatbots and every other user of the helper. `fit.nit`/`fit.nfev` and `params.spearman_a/b` in `result.json` will show it.
2. **Calibration source (intentional adaptation).** Ours fits the 2PL on the evaluated models' free metric binarized at the global mean (`atlas.py:23-27`). The original fits a 3PL by EM on ~4k separate training models in chunks, linked by mean–sigma (`01_fit_irt.r:96`, `02_wle_scoring.r:64-83`). The benchmark has no training split.
3. **Parameter clipping.** `atlas.py:28-29` clips a to [0.1, 5] and b to [−5, 5]. The original's a ranges from −16 to 35, used with its sign in catR (`03_atlas_cat.r:80`); negative-a items become weak positive items in ours.
4. **2PL instead of 3PL.** The guessing parameter g (up to 0.99) is dropped from selection and from the prediction of unseen items (`04_pirt_accuracy.r:61-73` vs `irt_chatbots.py:45`). The original also predicts g for items with a ≤ 0 (`04:63-65`).
5. **Stopping rule (interface limitation).** Ours gives every model k = budget // n_models items (`atlas.py:33`). The original stops at SE ≤ 0.1/0.2/0.3, with 30 to 500 items (`03:222`, `:376-377`).
6. **Ability estimate.** During selection, ours takes one Newton step per item with Hessian + 0.1, clipped to [−4, 4] (`atlas.py:56-64`), and the final estimate is the N(0,1) MAP (`irt_chatbots.py:41-44`). The original uses EAP on a 33-point grid at every step (`03:206-208`). The SE that drives the original's stopping is catR's default "BM" SE, 1/√(I(θ)+1), not the posterior SD (`03:211`).
7. **Selection randomness.** Ours is deterministic MFI from θ=0, so all models get the same first item and the `seed` is ignored (`atlas.py:41-52`). The original picks the first item at random among |b| < 0.5 and then at random among the 5 most informative (`03:164-184`). Small effect on MAE, large effect on item overlap.
8. **Quirks in the original that the harness reproduces rather than fixes.** p-IRT averages over the item bank (627 items for TruthfulQA, 5,600 for HellaSwag), while "actual accuracy" averages over all test items (644, 5,711) (`04:92` vs `05:39`). `sample(x, 1)` with a single candidate samples from 1:x (`03:175`). Ours is scored against the same truth, so the bank/test gap affects both sides equally.
