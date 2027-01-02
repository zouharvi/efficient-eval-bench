# Fluid Benchmarking

Original: https://github.com/allenai/fluid-benchmarking (commit d704b14), `fluid_benchmarking/engine.py` (`run_fluid_benchmarking`, `select_mfi`) and `fluid_benchmarking/estimators.py` (`ability_estimate`).
Data: Hugging Face dataset `allenai/fluid-benchmarking` at revision e0a11a3 (2PL IRT models for 6 benchmarks, binary responses of 452 pretraining checkpoints of 6 LMs), sha256-checked in `setup.sh`.
Ours: `efficient_eval_bench/methods/fluid_benchmarking.py` ("Fluid Benchmarking (CAT)"), final estimate by `_irt_predict` in `efficient_eval_bench/methods/irt_chatbots.py:38`.

Target: `orig/notebooks/demo.ipynb` cell 8 prints the first 5 abilities `[0.404, 0.818, 1.035, 1.357, 1.587]` and items `hellaswag_760, 3081, 3518, 8158, 347` (olmo2-7b, HellaSwag, last checkpoint, start ability 0, MAP). Also `orig/results/experiments.jsonl`, the released paper runs (`abilities_fb`, `items_fb` for all 2712 checkpoint × benchmark rows).
The paper reports validity / variance / saturation / efficiency of ability estimates over training checkpoints, not MAE of accuracy, so no paper table number is targeted.

## What runs

Nothing from `orig/` is executed except importing `fluid_benchmarking.engine` and `fluid_benchmarking.indexing`. `experiments.pkl` is never loaded (pickle); the jsonl is read as data.
Without `REPRO_PIN=1` both sides run in the active environment. The original pins no versions (`pyproject.toml`), so `orig_venv` gets the latest numpy / pandas / scipy; versions are recorded in `work/orig.json`.

1. `run_orig.py`: loads the data as `orig/fluid_benchmarking/datasets.py` does (binarise at 0.5) and runs the original engine (n_max=500, MAP) on every checkpoint under four configurations:
   - `paper`: released IRT parameters, start ability = mean Open LLM Leaderboard ability (`orig/scripts/run_experiments.py:53`). Compared with `experiments.jsonl`.
   - `true0`: released IRT parameters, start ability 0 (the demo setting).
   - `inj0`: released parameters clipped to what our heuristic can express (a in [0.5, 3], b in [-2.94, 2.94]), passed through our heuristic (see below).
   - `heur0`: our heuristic (a, b) computed from the checkpoints' responses.
   Writes per-checkpoint abilities, the plug-in accuracy (observed responses on administered items + 2PL prediction elsewhere, the same construction as `_irt_predict`) and the IRT-only accuracy at n in {10, 20, 50, 100, 200, 500}.
   Lines 36-41 of our `fluid_benchmarking.py` (the (a, b) heuristic) are transcribed in `our_params` so the original can be fed exactly our parameters.
2. `run_ours.py`: calls `fluid_benchmarking_budgets` unchanged; `_irt_predict` is wrapped (not modified) to record which items our loop administered and the (a, b) it used. Models = checkpoints of one LM, one call per (LM, benchmark).
   - `inj`: `scores` = binary responses, `scores_metrics` = a matrix whose per-item mean and std make our heuristic return the clipped released (a, b). This puts our real code path under the original protocol (externally fitted IRT parameters).
   - `heur`: `scores_metrics` = `scores`, i.e. how the benchmark calls it.
   - `est`: our `_irt_predict` alone with the released parameters on the items the original administered (`true0`).
3. `compare.py`: MAE (vs full-benchmark accuracy) and Kendall tau (across checkpoints), per (LM, benchmark) cell, averaged over the 36 cells; writes `result.json` and `report.md`.

Runtime: about 30-60 min on a 32-core CPU box (orig: 4 × 2712 runs of 500 MAP updates; ours: 2 × 36 calls with 6 budgets), no GPU. Needs network for the clone and ~70 MB of data, ~16 GB RAM (forked workers build our `Data` dicts for MMLU / HellaSwag).

## Reading the result

- `env_ok`: the original engine reproduces the demo printout exactly (3 decimals, same items) and the released `items_fb` for at least 99% of rows. If false, data or version drift; nothing else is trustworthy.
- `match_method` (headline): ours `inj` vs original `inj0`, same (a, b), same start, same responses. Tolerance declared in advance, per budget: |mean paired difference over cells| ≤ max(0.005, 2 se) for MAE and ≤ max(0.03, 2 se) for tau. The original's tau uses its ability (what the paper ranks by), its MAE the plug-in accuracy. `reproduced` if all six budgets pass, `partial` if some do.
- `match_loop`: the same with our heuristic (a, b) on both sides; isolates the selection loop and the final estimator from the parameter source.
- `selection_*`: Jaccard of administered item sets and median |θ_ours − θ_orig|; `first_diff_median_at_500` is where the item sequences first diverge.
- `estimator`: our `_irt_predict` MAP vs the original MAP on identical items; should agree to ~1e-6 except where the original's [-4, 4] clip binds.
- `orig_true0` / `orig_paper` vs `orig_inj0`: what clipping the released parameters costs the original. `ours_heur` vs `orig_paper`: our method as the benchmark runs it vs the paper's method; different item parameters and start, informational only.

Expected issues from reading the code, before running (largest expected effect first):
1. Item parameters (intentional adaptation, but the discrimination heuristic looks like a bug). Ours `fluid_benchmarking.py:36-41`: b = −logit(clip(mean metric, 0.05, 0.95)), a = clip(4·std, 0.5, 3), computed on the evaluated models' metric. Original: 2PL fitted with py-irt (hierarchical priors, `orig/irt/fit_irt_model.py:57-77`, `orig/irt/two_param_logistic.py:71-90`) on 102 Open LLM Leaderboard models, a unbounded (up to 13 on HellaSwag). For a binary metric std = sqrt(p(1−p)), so our a is a function of b and carries no discrimination information; a ∈ [0.87, 2]. Clipping to our range changes a for 1% (GSM8K) to 54% (MMLU) of items, b for 14% (GSM8K) to 42% (TruthfulQA).
2. Ability used for selection (bug relative to the paper). Ours `:78-83` takes a damped gradient step θ += a(y−p)/(1+0.1n), clipped to [−4, 4]; the original re-estimates θ by MAP on all administered items after every response (`engine.py:159-200`, `estimators.py:83-151`). Our θ lags, so early items are chosen near b ≈ 0 rather than near the model's ability; this changes the item set, not the estimator.
3. Final estimate (intentional adaptation). Ours returns observed scores + 2PL prediction at a MAP θ (`irt_chatbots.py:38-48`: N(0, 1) prior, 20 undamped Newton steps from 0, no range clip); the original returns the ability itself (Newton with backtracking, tol 1e-6, clip [−4, 4]). Numerically the two MAPs should agree; the accuracy mapping is ours.
4. Start ability (minor). Ours θ0 = 0 (`:55`); the paper's experiments start at the mean leaderboard ability (`run_experiments.py:53-55`), the demo at 0. Matters only for the first few items.
5. Response type (adaptation). The original requires binary responses (`engine.py:154`, binarised at 0.5 in `datasets.py:32`); ours accepts continuous paid scores in the update and in `_irt_predict` (assumes [0, 1], see AUDIT_REPORT "Score scale").
6. Cost-weighted Fisher information (`:70`) and tie-breaking (argmax over set order vs index order): no effect with unit costs and continuous parameters.
7. Protocol: the paper tracks one LM's checkpoints with item parameters from independent models; our benchmark fits (a, b) on the same models it evaluates (transductive). `heur` shows that setting; it is not the paper's.
