# Scaling Law IRT Recovery

Original: https://github.com/testofschool/evaluation-failure-scaling-law (commit b8b27df), `src/grid_sweep_final.py`.
Ours: `efficient_eval_bench/methods/scaling_law_eval_failure.py` ("Scaling Law IRT Recovery").

Target: the 150-cell grid sweep of arXiv:2605.11205 §5.3 / Figure 1 / regression table: worst simple-average rho 0.242 (biased missingness) and 0.770 (MCAR),
minimum cell-mean IRT rho 0.993, interaction gamma3 = +0.199 (R² 0.777) biased and +0.063 (R² 0.878) MCAR, power-law R² 0.587.
The four-domain experiments (§5.1-5.2) have no released code (`orig/KNOWN_DISCREPANCIES.md`, D-3), so they are not checked here.

## What runs

There is no data to download: the sweep simulates J=10 systems x I=10 items with K=100 binomial trials per cell.
`orig/outputs/grid_summary.csv` is the authors' committed output.

1. `run_orig.py`: imports `grid_sweep_final.py` and runs the loop of `run()` (lines 136-198) with the original's functions and seeds.
   It also runs the original's `fit_irt` on the MCAR arm, which the original skips, and simulates a fully observed matrix per run from a separate seed.
   The figures are skipped. The regression and power law are transcribed from lines 287-305 and 321-342.
   Masks, responses and rho values go to `work/orig.npz`.
2. `run_ours.py`: three runs per cell and seed, scored by the Spearman rho between `model_estimate` and the true abilities:
   - `patched_biased` / `patched_mcar`: our function sees the original's mask, replayed through a fake `np.random.default_rng`, and the original's responses. This compares the estimators on identical observations.
   - `native`: our own random acquisition on the fully observed matrix, with the same number of observations as the original's MCAR mask.
3. `compare.py`: writes `result.json` and `report.md`.

`SMOKE=1` runs 2 seeds per cell instead of 15. Full runtime is about 9 min on one core (M-series Mac: 460 s original, which fits 2 x 2,100 L-BFGS-B problems with 30 parameters, plus about 1 min ours). Memory is under 1 GB.

## Reading the result

- `env_ok`: the original reproduces the paper numbers above. Tolerances are 0.02 on rho, 0.03 on R², and max(5%, 2 se) on gamma3. The authors report byte-identical CSVs, so `committed_max_abs_diff` should be 0. A nonzero value means numpy/scipy drift.
- `match_component`: same biased masks and responses, our rho vs the original IRT rho. Grid mean over the 140 cells with S > 0, paired over seeds, tol max(0.005, 2 SE).
- `match_method`: our native acquisition vs the original IRT on its MCAR masks, unpaired, same tolerance.
- `reproduced` = both match; `partial` = one; `mismatch` = neither; `blocked` = env_ok false.
- The by-sparsity table also shows simple averaging (`orig avg`), the baseline IRT is supposed to beat.

## Expected issues from reading the code

1. Model: ours is a 1PL Rasch model with no discrimination (`scaling_law_eval_failure.py:69-106`). The original is a 2PL with log a per item (`grid_sweep_final.py:105-108`), and the paper's data are generated with a in [1, 3] (`:22`).
2. Likelihood: ours treats the min-max rescaled proportion as a single Bernoulli-like target (`:66-67`, `:91`, `:103`). The original weights by K=100 trials (`:110`), and the rescaling changes the logit scale.
3. Priors and optimiser: the original runs penalized joint MAP with N(0,1), N(0,2) and logN(0,0.5) priors in one L-BFGS-B call (maxiter 80, `:107`, `:114-117`). Ours runs 25 alternating damped Newton steps with a -0.1 Hessian ridge and no prior term in the gradient (`:82-106`), clipped to [-5, 5].
4. Estimate: the original ranks by theta (`:158-159`). Ours returns per-item predictions with the observed scores kept (`:112-114`), so `model_estimate` is a mix of fitted probabilities and raw observed proportions. Under difficulty-biased missingness, the observed part carries the simple-average bias this paper is about. This is likely the largest difference in `match_component` at high S.
5. Acquisition: ours guarantees 1 random item per model (`:39-43`), then draws uniformly from unobserved cells (`:50-58`). That is MCAR only. The original's MCAR mask guarantees at least 2 per system and 3 per item (`:63-84`), and its headline uses a difficulty-biased mask (`:28-61`), which our interface cannot express. That is why `native` is compared with the original IRT on MCAR, not with the headline.
6. Full observation returns the ground truth (`:61-63`), like the original's S = 0 shortcut (`:157-162`). Both give rho of about 1 there, and these cells are excluded from the match grid means.
