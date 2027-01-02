# Active Testing (LURE)

Original: https://github.com/jlko/active-testing (commit 2807fac), `activetesting/acquisition.py`, `risk_estimators.py`, loop in `main.py`.
Ours: `efficient_eval_bench/methods/active_testing.py` ("Active Testing (LURE)").

Target: Fig. 3(a) of arXiv:2103.05331 (GP model / GP surrogate / data drawn from the GP prior, `conf/paper/SyntheticGPGP.yaml`, 50 points, 45 test points, 5000 runs).
The paper has no results table; the text claims (Sec. 5.1) that after 5 acquired test points the standard deviation of active testing is
as low as i.i.d. acquisition's at step 40, and that R_LURE is unbiased. Both are checked. No data download: the original generates the data.

## What runs

Original side needs numpy, scipy, sklearn, omegaconf and pandas only. torch models, keras datasets and hydra are only used by the image experiments
and are stubbed; `np.int`/`np.float` (removed in numpy 1.24) are aliased. With `REPRO_PIN=1` the original side runs in `orig_venv`.

1. `run_orig.py`: the loop of `main.py:41-105` with the original classes (`Experiment`, datasets, models, acquisitions, risk estimators),
   seeded per run (`np.random.seed(run)`) instead of one stream, so both sides see the same 5000 datasets. Four acquisitions per run:
   Random (+ R_iid), GP surrogate retrained after every acquisition (the paper's active testing), the same surrogate never retrained
   (original `lazy` option with an empty schedule), and the true-loss proposal. Saves estimates, chosen positions and acquisition probabilities,
   and the static surrogate's expected loss on the test points.
2. `run_ours.py`, on the same true losses: a target model `t` with the losses as scores plus two helper models with metric `+q` and `-q`,
   so our cross-model std proposal is proportional to `q`:
   - `static`: `q` = the original's static surrogate expected loss (own RNG).
   - `trueloss`: `q` = true loss (informational; the original's estimate is exact, ~1e-18, so a ratio or bias test is meaningless; ours is off by eps).
   - `onemodel`: only the target model, as the benchmark calls it on a single model: std is 0, so the proposal is uniform (= i.i.d.).
   - `replay_static` (first 200 runs): `np.random.default_rng` patched to return the original's chosen positions, so both pick the same items.
3. `compare.py`: writes `result.json` and `report.md`.

Runtime: ~0.15 s per run on the original side, ~0.2 s on ours (single core); with all cores a few minutes. Memory < 1 GB. CPU only.
`SMOKE=1` runs 100 runs; `AT_WORKERS` caps worker processes.

## Reading the result

- `env_ok`: sd(active testing, M=5) / sd(i.i.d., M=40) <= 1.5 (lenient: the claim is read off a figure) and the retrained LURE estimate is unbiased (|mean error| <= 3 SE at every M). If false, `blocked`.
- `match_estimator`: same items; ours equals the original LURE formula (`risk_estimators.py:109-124`, transcribed and checked against the original's own output) evaluated on our acquisition probabilities, rel tol 1e-9. Tests LURE weights in isolation. The `eps effect` line shows how far our eps moves probabilities and estimates from the original's.
- `match_proposal`: ours with the static surrogate vs the original's static surrogate, mean over M of log(sd ratio), tol max(0.05, 2 bootstrap SE); ours unbiased.
- `match_method`: ours (static, the best our interface can express) vs the paper's retrained active testing, same statistic.
- `reproduced` = all three; `partial` = estimator and proposal; `mismatch` otherwise.

## Expected issues from reading the code

1. No surrogate and no retraining (largest, by design of our interface). Original: q(i) is the surrogate's expected loss of the evaluated model,
   `(mu_s - mu_m)^2 + std_s^2` (`acquisition.py:443`), the surrogate refit on train + observed test after every acquisition (`acquisition.py:290-300`).
   Ours: one static q per item from the cross-model std of the metric (`active_testing.py:26-30`), shared by all models; q is never updated.
2. With one model, or when models agree on the metric, std = 0 and ours falls back to uniform sampling (`active_testing.py:29-30`), i.e. i.i.d. evaluation.
   The proposal measures model disagreement, not the expected loss of the model being evaluated.
3. LURE weights (`risk_estimators.py:101-124` vs `active_testing.py:58-64`) are the same formula; ours adds eps = 1e-4 * max std to every q (`:29-30`),
   which slightly changes probabilities of near-zero-q items.
4. Sampling: original `np.random.multinomial` on the global RNG (`acquisition.py:79`), ours `default_rng(seed).choice` (`:54`). Seed noise only.
5. Budget: ours sets M = budget // n_models (`:34`) and returns the full mean when M >= N (`:36-38`); the original runs to M = N.
6. Clipping: the original can floor q at a fraction of uniform (`acquisition.py:206-210`, off for this config, paper uses alpha = 0.2 elsewhere); ours has no clipping beyond eps.
