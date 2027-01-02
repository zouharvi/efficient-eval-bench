# SySRs Bandit

Original: https://github.com/zifanlyu/llm-bandits-sysrs (commit ed01a43), `bai_algs.py` (`smart_successive_rejects_wo_replacement_no_budget_limit`), protocol in `main_results/run_bai_experiments.py`.
Ours: `efficient_eval_bench/methods/syrs_bandit.py` ("SySRs Bandit").

Target: Table 2 of arXiv:2606.07726, SySRs identification accuracy averaged over the 15 datasets at budgets of 8/12/16/20/25/30/35% of all model/query pairs:
83.5 / 95.1 / 98.5 / 99.6 / 99.9 / 99.9 / 100.0 (%, rounded down to 0.1). The SR and SyUS rows are checked as well, for information only.

## What runs

Data: the released matrices `orig/datasets/<name>/model_accuracies_filtered.pkl` (models x queries, plain git files). They are loaded with an unpickler that only accepts numpy arrays. They were pickled with numpy 2, so the original side needs `numpy>=2`. With `REPRO_PIN=1`, `orig_venv` gets `numpy==2.2.6`, since `requirements.txt` is unpinned.

1. `run_orig.py`: for each dataset and budget (`run_bai_experiments.py:210-225`), it runs the original Smart-SR (SySRs), SR and Naive-Baseline (SyUS) with k=1000 runs each. Every function reseeds with 42 on entry, so datasets run in parallel processes. It records the arm each run picks, the task sequences of the first 200 Smart-SR runs (by wrapping `np.random.choice`), and the reallocated phase schedule `nk`. The three lines that build `nk_original` are transcribed from `bai_algs.py:767-772`, and the reallocation itself is the original `_reallocate_budget_across_rounds`.
2. `run_ours.py`: runs ours on the same matrices and budgets. `_water_fill` is wrapped so it can read the caller's elimination state, giving the survivor and the per-phase schedule. There are three modes:
   - `native` (1000 runs): our own RNG with the model order shuffled per run. Our tie-break takes the first model in order, so a random order turns it into random tie-breaking, as in the original.
   - `paired` (200 runs): the shuffled order again, but our item pool is the original's task sequence for the same run, with the remaining items appended. This isolates the schedule and elimination from the sampling.
   - `sorted` (200 runs): the released model order (arm 0 is the best model), which shows the effect of deterministic tie-breaking.
3. `compare.py`: writes `result.json` and `report.md`.

`SMOKE=1` runs 3 datasets with k=50 (orig) and 20/10/10 runs (ours), in under 1 min. The full run takes about 1 h for the original (gpqa, musr and ifeval at ~40 min each, in parallel) and about 10 CPU-hours for ours (~10 s per run on the 450-model datasets), so ~1.5 h with `SYRS_WORKERS=8`. Memory is under 1 GB per worker. Run counts can be overridden with `SYRS_K`, `SYRS_OURS_RUNS`, `SYRS_PAIRED` and `SYRS_SORTED`.

## Reading the result

- `env_ok`: the original's SySRs accuracy, averaged over datasets, matches Table 2 within max(2pp, 2 SE) + 0.1 at all 7 budgets. If false, status is `blocked`.
- `match_method`: ours (`native`) vs orig on the same machine, per budget, tol = max(1pp, 2 SE of the difference). The selected model is the argmax of the estimates we return, which is what the benchmark sees.
- `match_survivor`: the same check, but the selected model is our last non-eliminated model, i.e. the algorithm's own answer.
- `reproduced` = both match; `partial` = one; `mismatch` = neither.
- `paired agreement` is the fraction of runs where our survivor equals the original's pick on the same task sequence. `max nk diff` compares the cumulative items per phase.
- The selected model counts as correct when it is the model with the highest mean (`true_best_arm`, 0 on every released matrix, as `bai_algs.acc` assumes).

## Expected issues from reading the code

1. Schedule (likely the main mismatch). Ours forces at least one new item per phase (`syrs_bandit.py:47`, `max(n_prev + 1, ...)`) and stops when the budget is spent (`:52`). The original's `nk` is the running maximum of `ceil(c / (K+1-k))` (`bai_algs.py:769-772`), so many early phases add no items and eliminate on the data already seen (`:796`, `extra == 0`). On commonsense at 8%, 38 of 82 phases add nothing in the original. Ours spends that budget early and runs out at 51 items, so its last 29 phases, including the top-2 decision, add nothing and decide on those 51 shared items; the original's final phase uses 360.
2. No reallocation. When late phases would exceed the number of queries, the original scales the earlier phases up so that the whole budget goes to elimination (`_reallocate_budget_across_rounds`, `bai_algs.py:474-616`). Ours caps at `n_items` (`syrs_bandit.py:47,50-51`) and hands the leftover to `_water_fill` after elimination (`:68-74`), where it does not affect the selection.
3. Tie-breaking. Ours eliminates the first minimum in model order (`syrs_bandit.py:64`). The original breaks ties at random (`random_argmax`, `bai_algs.py:53-70`). Ties are common with binary scores and small n, so if models come sorted best-first, ours eliminates the better one (`sorted` mode).
4. Output. Ours returns estimates for every model, and `_water_fill` gives eliminated models extra items afterwards, so the argmax of the estimates can differ from the survivor. The original returns the survivor only (`bai_algs.py:818`).
5. Budget accounting. The original's schedule can overspend slightly through `ceil` (e.g. 14478 vs 14442 on commonsense at 35%). Ours never exceeds the budget.
6. Original only: `np.divide(sums, counts, where=counts > 0)` has no `out=` (`bai_algs.py:812,819`), so arms with zero counts get uninitialised means. Every arm has data at these budgets, so this is not exercised here.
7. Cost (ours only). Means are recomputed from the Python dicts in every phase (`syrs_bandit.py:63`), which is O(K · sum of nk), about 10 s per run for 450 models.
