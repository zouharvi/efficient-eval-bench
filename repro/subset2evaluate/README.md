# subset2evaluate

Original: https://github.com/zouharvi/subset2evaluate at `a5ce15f` (`subset2evaluate/methods.py:17-59` `metric_avg`, `metric_var`, `metric_consistency`; `select_subset.py:7-68` `basic`).
Ours: `efficient_eval_bench/methods/subset2evaluate.py`, registered as "Metric Variance", "Metric Average (difficulty)", "Metric Consistency" in `efficient_eval_bench/methods/__init__.py`.
Our wrapper calls the installed PyPI package `subset2evaluate`, so this mostly tests the wrapper (budget to item count, metric plumbing, estimate) and that the installed package is the same code.

Target: README "Usage" MT table, MetricX-23, avg correlation over 9 WMT23 sets and 10 subset sizes: 93.8% (metric_var), 92.9% (metric_avg), 94.2% (metric_cons); clusters 3.22 / 3.16 / 3.24.
These rows were added in `3e18ad4` (Jan 2025, `experiments/32-benchmark_readme.py`). At that commit the correlation was Spearman, `PROPS = np.geomspace(0.05, 0.5, 10)`, and the data were the first 9 sets with more than 500 items of `load_data_wmt_all(normalize=True)`. The current code uses Kendall, `linspace`, and a different list starting with WMT25. The harness rebuilds the Jan 2025 protocol on the current loader.
Also recorded: README "Advanced Usage" example, wmt23/en-zh metric_var top 23, Spearman 0.8714 (informational).

## What runs

`setup.sh` clones the original, downloads `mt-metrics-eval-v2.tgz` (~1 GB, from the URL in `orig/subset2evaluate/utils.py:127-142`) into `orig/data/`, or symlinks `S2E_MTME_DIR`. With `REPRO_PIN=1` it builds `orig_venv` with `numpy==2.2.3 scipy==1.15.2` (the original pins nothing; these are from Jan 2025) plus the `subset2evaluate==1.0.27` wheel with `--no-deps`, which is only there for package metadata (`load_data_wmt` calls `importlib.metadata.version`). The original code is imported from `orig/`, never installed.

1. `run_orig.py` (orig code imported from `orig/`):
   - loads the Jan 2025 candidate list (`wmt23.sent/en-de`, 9 WMT23 pairs, then WMT24) with `load_data_wmt(normalize=True, zero_bad=True, file_protocol=<Jan 2025 priority: esa, da-sqm, mqm, ...>)`, keeps the first 9 with more than 500 items;
   - runs `select_subset.basic(method, metric="MetricX-23")` for the 3 methods and evaluates each prefix of size `int(N * prop)` with Spearman (transcribed from `eval_subset_correlation` at `3e18ad4`), the current Kendall `eval_subset_correlation`, `eval_subset_error`, and `eval_subset_clusters`;
   - the same on 10 synthetic matrices (16 models x 500 items, seeds 0-4, continuous metric and a Likert-rounded metric with many ties) with the benchmark's budget fractions 0.1..1.0;
   - dumps the loaded human/metric matrices to `work/orig_data.json`.
2. `run_ours.py`: converts those matrices to our `Data` (`scores` = human, `scores_metrics[model]["metric"]` = MetricX-23) and calls `METHODS_BUDGETS[...]` with budgets in item x model units, as `scripts/01-run_all.py` builds them. Records items, estimates (`model_estimate`), Spearman, and `meta_evaluate_scores_subset` Kendall/MAE. Also compares the AST of the used functions in the installed package with `orig/`.
3. `compare.py`: writes `result.json` and `report.md`.

Expected runtime: 15-30 min (download and loader parsing dominate; selection is seconds). CPU only, ~4 GB disk.

## Reading the result

- `env_ok`: the original reproduces each README correlation within 0.005 on 9 loaded datasets. A miss means data/loader drift since Jan 2025 (new MTME snapshot, protocol priority, reference systems), not our code.
- `match_component` (WMT) / `match_synth`: per prefix, our selected item set equals the original's (Jaccard 1, same k), per-model estimates equal the original `get_model_absolute`, and Spearman/Kendall/MAE agree within 1e-6.
- `match_method`: our average Spearman over the README protocol equals the original's within 1e-6.
- `status`: `reproduced` if all match and `env_ok`; `partial` if all match but `env_ok` is false; `mismatch` otherwise; `blocked` if no dataset loaded.
- `same_code_installed_vs_orig`: false means the PyPI version our wrapper uses differs from `orig/` in a used function.

## Expected issues from reading the code

1. Protocol (intentional adaptation): the original evaluates the top `int(N * prop)` items for prop in 5-50% and reports rank correlation and clusters; the benchmark gives budgets 10-100% in item x model units and reports MAE and Kendall. At 100% all three methods are equal to full evaluation. Ours estimates each model by the plain mean of its observed scores (`subset2evaluate.py:31`, via `subset_scores`), the same as `get_model_absolute` (`evaluate.py:733-746`).
2. Budget conversion `int(budget / len(models))` (`subset2evaluate.py:29`) floors twice with `scripts/01-run_all.py:52`. It can be one item lower than `int(frac * N)` for some float fractions. `match_synth` checks `k` equality on the benchmark's exact budgets.
3. Metric direction (intentional, data design): `metric_avg` ranks by `-mean(metric)` (`methods.py:17-21`), so the "difficult" items are those with the lowest metric. The benchmark's WMT25 loader passes raw MetricX-25 (lower = better), so there it picks the items with the lowest predicted error. `metric_var` and `metric_cons` do not depend on the sign.
4. Ours points `scores` at `scores_metrics` and keeps the human scores as `scores_true` in a deep copy (`subset2evaluate.py:16-21`). The copied `scores_true` is unused by these methods. A metric value of `None` crashes `np.var`/`np.average` on both sides; no fallback.
5. `metric_cons` returns 0 for constant per-item metric vectors (`methods.py:53-55`). Many ties (Likert metric) make the order rely on Python's stable sort over input order. Both sides see the same order, so this is identical here but order-dependent in general.
6. Cost-aware selection (`select_subset.costaware`) and the other selectors (diversity, IRT, PreCOMET) are not wrapped. The benchmark sets `cost = 1`.
7. Version drift: `pyproject.toml` requires `subset2evaluate>=1.0.23`. The three functions and `basic` changed only in formatting since Jan 2025 (`acab567`); the AST check confirms this for the installed version.
8. Upstream, not ours: `evaluate.main_cli` passes `(data_old, data_new)` into `eval_clucor(data_new, data_old)` (`evaluate.py:836`). The README CLI example (87.1%, 2.70) therefore scores the unsorted data and does not reflect the method, so it is not used as a target.
