# Valid Best Model (PULSE)

Original: https://github.com/elad-tolo/pulse-llm-eval (commit d9a01db), `test_with_train_side.py`, `bandit_si.py`, `bandit.py`.
Ours: `efficient_eval_bench/methods/valid_best_model.py` ("Valid Best Model (PULSE)").

Target: Figure 1 of arXiv:2605.10405. These are the LLM calls (after one 64-item warm-up batch per model) needed to reach 95% top-1 best-model accuracy, for UCB-E and PULSE on 1000-model subsets with top-2 gap 0.02 and 0.03:

| | Δtop2 | UCB-E | PULSE | saved |
|---|---|---|---|---|
| Bench 1 (MMLU-Pro) | 0.02 | ~182k | ~98k | 46% |
| Bench 1 (MMLU-Pro) | 0.03 | ~143k | ~96k | 33% |
| Bench 2 (BBH+GPQA+IFEval+MATH+MuSR) | 0.02 | ~104k | ~80k | 23% |
| Bench 2 (BBH+GPQA+IFEval+MATH+MuSR) | 0.03 | ~87k | ~68k | 22% |

The "saved" percentages are printed on the figure. The bar ends are read off the axis, so they are only good to about ±5k. Sec. 4 says Bench 1 is MMLU-Pro. The plotting code (`plot_budget_to_95_bars.py:17-20`) lists bbh first, so `compare.py` also reports whether the swapped mapping would fit.

## What runs

Data: the matrices the paper cites (App. C), from skbwu/efficiently-evaluating-llms at commit 857ee18 (`data/processed/*.zip`, ~54 MB, ~1 GB unzipped). `M1.csv` (older models) becomes `train.csv` and `M2.csv` (newer models) becomes `test.csv`, as in the original README. The Δtop2 subsets are built with the original `build_test_subsets.py`.
With `REPRO_PIN=1`, `orig_venv` gets torch 2.5.1 (CPU wheel), numpy 1.26.4, pandas 2.2.3 and tqdm. The original pins nothing.

1. `run_orig.py prep`: for each of the 4 settings, the original stage A (`_materialise_si_cache_for_test`: rank-100 MF on the train models) and stage B (`populate_prewarm_cache`: per-seed U prewarm on the init mask). Hyperparameters come from `configs/cvopt_*.json` and match the README table and App. C.1.
   The paper ran A/B on GPU with batch 131072. On EC2 that path is used when CUDA is available. Without CUDA, the stage-A CPU branch (`test_with_train_side.py:127`, batch 4096) is rerouted to the same device kernel with batch 131072 on CPU, so the optimisation matches the paper. Stage B already uses the device kernel.
2. `run_orig.py run`: stage C, `run_single_variant_wor_si` for `std_wor` (UCB-E) and `cv_wor` (PULSE). Settings are batch 64, budget 400000, a=1, `SI_WARMUP_STEPS=0`, `SI_TRAIN_EVERY=1000`, retrains on CPU, and seeds `exp_idx*10000` for exp_idx 0..99 (`VBM_SEEDS`). The paper used 500 seeds.
3. `run_ours.py`: `valid_best_model_budgets` on the same 1000x(9.5k|12k) test matrices, 100 seeds (`VBM_OURS_SEEDS`), at budgets of 64000 (warm-up) + 0..400000 in 6400-call steps. Our budget includes the warm-up cost.
   - `matched`: `batch_frac = 64/n_items`, so the batch is exactly 64 as in the paper.
   - `default`: our default `batch_frac=0.05` (478-602 items). Its warm-up alone (1000 x 478+) exceeds the paper's whole 464k spend, so it only shows what the benchmark default does at this budget.
   - Two shims keep memory sane. Items expose `scores` through a dict-like view of the matrix column. Our function's per-item output vectors (one 12k list per model per budget, ~24 GB per run) are reduced to their mean, which is all `model_estimate` reads. `shim_check` asserts that the estimates are identical with and without the shim on a small matrix.
4. `compare.py`: budget-to-95% via the original's bootstrap (`make_budget_to_95_csvs._bootstrap_cells_to`, B=200) and a paired bootstrap of "saved". Writes `result.json` and `report.md`.

`SMOKE=1` runs one setting (bbh, 0.02), 3 seeds and a 70400-call budget, end to end. Its numbers mean nothing.

Runtime estimate (full): stage A is a few minutes per family on CPU, and stage B is about 1 s per seed. Stage C PULSE costs about 3 min per seed on CPU (smoke: 40 s for 1100 of the 6250 steps; the paper says ~60 s), and UCB-E a few seconds. With `VBM_WORKERS=8`, the original takes roughly 2.5 h for 4 settings x 100 seeds. Ours (matched) takes about 6 min per seed (smoke: 60 s for 1100 steps), which is roughly 5 h for 4 x 100 seeds. Set `VBM_OURS_SEEDS=50` to halve that. Each worker holds the stacked matrix (up to 155 MB) plus its working copies, about 1-1.5 GB per worker.

## Reading the result

- `env_ok` (per setting): the original's PULSE saving over UCB-E is within max(10pp, 2 sd) of Figure 1. If any setting fails, the status is `blocked`. `abs_ok` (both bar ends within 25%) is informational, because the bar ends come from reading the figure.
- `match_method` (per setting): ours (matched) budget-to-95% vs the original PULSE on the same 6400-call grid, within max(10%, 2 sd), and ours must reach 95% in at least half the bootstrap resamples. `reproduced` means all 4 match, `partial` some, `mismatch` none.
- Also reported: the mean |accuracy difference| between ours and PULSE over the grid, the final accuracy, and ours at the default batch.

## Expected issues from reading the code

1. No side information (main effect). The original fits V on the 2.2k older models and keeps it frozen, refitting only the test models' U on observed cells (`bandit_si.py:335-370,459-487`; rank 100, BCE on sigmoid logits). Ours has no train split. It fits a rank-2 TruncatedSVD of the mean-imputed observed test matrix (`valid_best_model.py:50-57`), so early predictions are close to row means and carry little item-level signal. Expect ours to land near or behind UCB-E, not PULSE.
2. Refit cadence: ours refits every `tau=10` steps (`valid_best_model.py:91-92`), the original every 1000 steps (`bandit.py:589-593`, `SI_TRAIN_EVERY`).
3. CV coefficient: the original is EB-optimal, `λ = clip(1 - F·Z̄/(S + F²))` with `S = ((1-π)/π)Σf²`, where Z̄ is the mean of past HT residuals `Σ(Y - λf)/π`. It uses λ=1 when Z̄ ≤ 0 and resets at each retrain (`bandit.py:126-138,497-537,600-613`). Ours uses `1 - F·mean(raw residuals S - Ŝ)/(|U|·Σf²)` and never resets (`valid_best_model.py:77-82,86`). The two formulas differ.
4. Round estimator: identical algebra. `(Σ_O S + λΣ_U Ŝ + Σ_batch(S - λŜ)/π)/n` (`valid_best_model.py:83-84`) equals the original's `est_Y_step + λ(mean Ŝ - est_Ŝ_step)` (`bandit.py:313-321`). Both average the round estimates over pulls.
5. Default batch: ours uses `batch_frac=0.05` (`valid_best_model.py:11`), i.e. 478/602 items vs the paper's 64. The harness's `matched` run fixes this.
6. Fully evaluated models: the original replaces their estimate with the exact mean (`bandit.py:580`), while ours keeps averaging round estimates. This barely matters at a 464k spend.
7. Budget accounting: our budget includes the warm-up batch, but the original's `--budget` excludes it (`bandit.py:428-431`). The harness adds 64000.
8. RNG: `default_rng(seed)` vs `np.random.seed(exp_idx*10000)`. The init masks differ, so this is seed noise only.
9. Original quirk, not tested: stage-A CPU and GPU paths use different batch sizes (4096 vs 131072, `test_with_train_side.py:127-136`), so a CPU-only rerun of the README commands gives a different proxy from the paper's.
