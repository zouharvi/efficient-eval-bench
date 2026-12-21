# LLM Selector

Original: https://github.com/RobustML-Lab/llm-selector (commit 15faa47), `methods/llm_selector.py` and baselines, protocol in `main.py`.
Ours: `efficient_eval_bench/methods/llm_selector.py` (`"LLM-Selector"`).

Target: arXiv:2510.09418v1 (the version the repo implements; later arXiv versions describe a different method, Select-LLM).
Table 1 annotation efficiency for near-best models (delta = 1/2.5/5%), the delta=0 efficiencies in Sec. 4.4.1 (Arena-Hard 58.33, MediQA 50.40, MT-Bench 40.00),
and Table 2 (LLM Selector's 95th-percentile win-rate gap at 80/90/95/100% identification). Six datasets, per-dataset pool size and (eps_loss, eps_draw) from Table 3.

## What runs

Data: `orig/<dataset>/judge.json` (oracle outcome vs the baseline model, -1/0/1) and `weak_judge.json` (10 k-gram weak judges, k=1..10), both in the repo. No downloads, no API calls.

1. `run_orig.py`: imports the original methods and calls them as `main.py:185-191` does, with `LLMSEL_REAL` realizations (default 1000; `main.py` uses 100, Table 3 says 1,000).
   Realization `s` seeds `random`/`np.random` with `s` and samples the pool with `random.sample`. The fork start method is forced because `helper._run_parallel` only passes the shared arrays to workers on Windows.
2. `run_ours.py`: for the same realizations and pools, builds `Data` with `scores` = oracle outcome, `scores_metrics` = the 10 weak judges (`wj1..wj10`), baseline appended as a model with all zeros, cost 1.
   Budgets are `b * n_models` for b = 1..n, so budget b is b annotated queries. The chosen model is the argmax of `model_estimate`, ties broken at random as the original does. Variants:
   - `native`: as above (ours only reads the first metric key, the unigram weak judge).
   - `ensemble` (informational): one metric, the mean of the 10 weak judges.
3. `compare.py`: original's metrics transcribed from `main.py:98-180`, writes `result.json` and `report.md`.

`SMOKE=1`: 10 realizations on mt-bench, medi_qa and arena-hard (~20 s). Measured at 100 realizations on 10 cores: original side 11 min wall (alpacaeval 4.7 min), ours 5.5 min.
So the default 1000 realizations take about 2 h + 1 h wall on 10 cores, or about 30 core-hours; set `LLMSEL_REAL=100` for a quick run. Memory < 2 GB, CPU only.

## Reading the result

- `env_ok`: share of paper cells (Table 1 efficiency within 10 pp, Table 2 gap within 2 pp) reproduced by the original code is >= 80%, at 100 or 1000 realizations, whichever is closer.
  Efficiency is a ratio of "first budget after which the identification curve stays at 1" indices, so single realizations move it by tens of pp; the tolerance is deliberately loose. If false, status is `blocked`.
- `match_method` (per dataset): identification-probability AUC over all budgets (mean over budgets of P(chosen = best)), ours `native` vs original LLM Selector on the same pools,
  within max(0.02, 2 SE of the paired difference). `reproduced` = all datasets match, `partial` = some, `mismatch` = none.
- Informational: AUC of the original random baseline, budget to stable 100% identification, our efficiency against the original baselines, mean win-rate gap at 10%/25% of the pool.

## Expected issues from reading the code

1. No oracle feedback (largest). Original updates the posterior with the oracle label of every annotated query (`orig/methods/llm_selector.py:43-45`) and picks the next query by expected posterior entropy under each weak judge (`:27-39`).
   Ours computes the posterior from the mean *metric* on the selected items (`llm_selector.py:47-53`) and never looks at `scores`, so the query order is fixed by the proxy alone and cannot correct itself from annotations.
2. Acquisition: ours maximises the posterior-weighted variance of the metric (`llm_selector.py:56-63`), with a softmax temperature 0.05 instead of the eps_loss/eps_draw likelihood. There is no per-dataset eps.
3. Only the first metric key is used (`llm_selector.py:22`): with the weak judges that is the unigram judge, whereas the original averages the expected entropy over all 10 (`orig/methods/llm_selector.py:23,27,37`).
4. First query: argmax of the metric variance over all models (`llm_selector.py:36`), compared with the original's entropy rule under a uniform prior.
5. `seed` is unused, so ours is deterministic given the data. Ties go to the lowest index (`np.argmax`).
6. Final choice: both take the argmax of the mean observed score on the selected items, so differences come only from the query order and tie-breaking.
7. Original baselines (only affect the "best baseline" that efficiency is measured against): `uncertainty.py:30` and `most_draws.py:23` index `[-i]`, so at i=0 they take the lowest-entropy / fewest-draw query first and then go from the top.
   `main.py:21` uses eps (0.2, 0.4) for every dataset; we use Table 3's per-dataset values. `main.py:164` reports gaps at 70/80/90/100% while the paper reports 80/90/95/100%.
