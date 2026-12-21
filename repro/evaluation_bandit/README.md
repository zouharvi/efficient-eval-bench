# evaluation_bandit

Original: https://github.com/zouharvi/evaluation-bandit (commit `c74c6f9e771699af1576aba0e576180b1248a5eb`), `evaluation_bandit/algorithms.py`, `simulation.py`, `scripts/03a-synth_compute.py`.
Paper: arXiv 2608.03437v2.
Ours: `efficient_eval_bench/methods/evaluation_bandit.py`, registered as "UCB", "Random (uniform)", "Random (nonsquare)", "Weighted Sampling".
"Random (uniform)" and "Random (nonsquare)" call the installed `evaluation_bandit` package. "UCB" and "Weighted Sampling" are our own batched numpy rewrites (`_fast_upper_confidence_bound`, `_fast_weighted_sampling`), so for these two the differential tests our code and not the package.

Target: paper Table 3 (App. C.4), synthetic "Homos." column, mean estimator: average τ_ω over 20 budgets (10%..100%) and 100 seeds.
Uniform 0.937, Uniform (sampling) 0.933, Sampling rank 0.977, Upper confidence bound 0.935.
The WMT results (Fig. 5, Tables 1-2) need the WMT data through `subset2evaluate` and are not run here.

## What runs

Synthetic data comes from the original's `utils.load_data_synth(heteroscedastic=False)`, with three sizes:
- `homo100`: 100 models × 500 items, 40 seeds. This is what `03a` runs (loader default `models=100`).
- `homo50`: 50 models × 500 items, 100 seeds. This is what the paper text states (|M|=50).
- `wmtlike`: 15 models × 570 items, 100 seeds. This is the paper's average WMT campaign size. It is closest to how our benchmark uses these methods, and our batch size is 10 of the 15 models here.

1. `run_orig.py` imports the original package from `orig/` and calls `simulation._simulate` (the per-seed body of `simulation.simulate`) on every (config, method, seed). Items are shuffled with a seeded `random.Random(seed)`. The original's "random" sorter reduces to an unseeded shuffle here (cost=1, one domain), so the `subset2evaluate` dependency is not needed. The global `random` is seeded per task, because the original algorithms draw from it unseeded. Methods: `uniform`, `uniform_nonsquare`, `weighted_sampling_rank` (1/rank), `ucb_c100sqrt2` (the code default, which `03a` uses) and `ucb_csqrt2` (γ=√2 as written in the paper, which is also our default). The script records per-budget τ_ω, τ, model MAE and per-model counts, and dumps the score matrices to `work/`.
2. `run_ours.py`: our wrapper on the same matrices, item order and budgets. The global `random` gets the same seed, so `uniform_nonsquare` is deterministic-comparable. τ_ω uses the original's weigher `1/(r+1)^2`, transcribed from `orig/evaluation_bandit/utils.py:75-90`. For information it also records our benchmark's `corr_wtau` (weigher `1/(r+1)`) and `mae_model`.
3. `compare.py`: writes `result.json` and `report.md`.

Expected runtime on 32 cores is 2.5-4 h. Nearly all of it is the original's pure-Python `weighted_sampling` and `upper_confidence_bound`: every step calls `statistics.mean` over all observed scores, which is O(B²), about 20-30 min per seed at 100×500. Our side takes minutes.
`bash run.sh --max-seeds 2` is a smoke test that runs in a few minutes. No GPU, no data download. The original side needs numpy, scipy and tqdm. `REPRO_PIN=1` builds `orig_venv` with numpy 2.2.6 and scipy 1.15.3. These are not the original's pins: its `pyproject.toml` only has lower bounds and there is no lock file.

## Reading the result

- `env_ok`: the original code reproduces all four Table 3 numbers within `max(0.005, 2·SE)` on `homo100` or `homo50`. `env_config` says which. Also shown, for information: orig UCB with c=√2 against the paper's UCB number, which shows which constant produced it.
- Per (config, method): the paired difference ours − orig of the per-seed τ_ω average (tol `max(0.003, 2·SE_paired)`) and of the model-MAE average (tol `max(0.002, 2·SE_paired)`), declared before running. Also reported: `counts_exact_frac`, the fraction of (seed, budget) where every model got exactly the same number of items (expected 1.0 for uniform and nonsquare if the installed package equals `orig/`; `installed_package_equals_orig` checks the sha256), `counts_rel_l1`, and the top-1 and top-3 true models' share of the budget at 30%.
- `match_method`: per registered method, all three configs match on both τ_ω and MAE. `ucb_c100sqrt2` is informational because ours uses √2. Status: `blocked` if not env_ok, `reproduced` if all four registered methods match, `partial` if some do, `mismatch` if none do.

## Expected issues from reading the code

Ranked by likely effect:
1. **UCB constant (intentional adaptation, effect large).** Ours uses `c=√2` (`evaluation_bandit.py:19`), as the paper says ("γ = √2 for UCB", Sec. 5.1). The original code defaults to `c=100·√2` (`algorithms.py:347`), and both `02a` (`scripts/02a-simulation_compute.py:347`) and `03a` (`scripts/03a-synth_compute.py:78-80`, no `c` passed) run with it, on scores in [0,1]. That makes UCB nearly round-robin, which explains why the paper's UCB (0.935) ≈ Uniform (0.937). The paper's UCB numbers therefore do not describe a √2 UCB. Ours concentrates on top models (see AUDIT_REPORT D).
2. **UCB batching (bug).** Ours gives one item to each of the top `BATCH_SIZE = max(10, min(100, n_models // 2))` models by UCB before recomputing (`evaluation_bandit.py:47,61-75`). The original gives one item to the top-1 model per step and recomputes (`algorithms.py:404-410`, `topk=1`). With 15-20 models the batch is 10 models, so at most 1/10 of each round can go to the best model. That is a different allocation rule, and it pushes UCB toward uniform over the top half. Expect a mismatch on `ucb_csqrt2`, largest on `wmtlike`.
3. **Weighted sampling batching (adaptation, effect small).** Ours draws `BATCH_SIZE` models i.i.d. from a ranking frozen for the batch (`evaluation_bandit.py:116,124-131`). The original re-ranks after every single evaluation (`algorithms.py:185-199`). The per-draw distribution is the same, only staler. The RNG is numpy `default_rng(seed)` instead of the unseeded global `random`, so only distributions are comparable.
4. **UCB `ln_total` (minor).** Ours uses the log of all counts, including exhausted models (`evaluation_bandit.py:55-56`). The original sums over the still-available models only (`algorithms.py:383`). Ties: ours uses `np.argsort(-ucb)` (unstable), the original uses stable `sorted` (`algorithms.py:405`).
5. **Unseeded nonsquare (reproducibility, not correctness).** `uniform_nonsquare` uses the global `random` (`algorithms.py:39`). Our registration passes `seed` but the wrapper does not seed it (`evaluation_bandit.py:168-169`), so "Random (nonsquare)" is not reproducible across runs. This harness seeds the global `random` itself.
6. **Meta-evaluation weigher (protocol).** The original's τ_ω uses `1/(r+1)^2` (`orig/evaluation_bandit/utils.py:78`). Our benchmark's `corr_wtau` uses `1/(r+1)` (`efficient_eval_bench/utils.py:56`). The two numbers are not interchangeable. The harness reports both.
7. **Not implemented by us.** The linear additive estimator (`estimators.additive`, paper Table 1 "Linear estimator") and the other bandits (successive rejects, confusion minimization, greedy oracle, ...). Not tested.
8. **Original-side oddities (unclear).** The paper says |M|=50 for the synthetic data, but `03a` uses the loader default of 100 models (`utils.py:297`). Hence both configs. `load_data_synth(bins=[0, 1])` computes `bins - score` with a Python list (`utils.py:319`), which looks like it raises TypeError. In the paper's Table 3 the Binary and Likert columns are identical between the mean and linear estimators. Only the homoscedastic column is used here. `uniform` appends a budget's output before adding the item that crossed it and emits at most one output per item (`algorithms.py:17-24`). That is harmless for our 10%-spaced budgets.
