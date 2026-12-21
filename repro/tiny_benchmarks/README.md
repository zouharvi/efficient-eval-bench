# tinyBenchmarks

Original: https://github.com/felipemaiapolo/tinyBenchmarks, `tutorials/anchor_points.ipynb`.
Ours: `efficient_eval_bench/methods/tiny_benchmarks.py`.

Target: anchor-point MAE on the 100 test models of the Open LLM Leaderboard data (`tutorials/data/lb.pickle`), 100 anchors per scenario.
The notebook prints 0.016 (TruthfulQA), 0.019 (GSM8K), 0.024 (Winogrande), 0.023 (ARC), 0.020 (HellaSwag), 0.028 (MMLU) for `clustering="irt"`.
The paper's IRT / p-IRT / gp-IRT estimators are not part of our implementation and are not tested.

## What runs

Both sides run in the active environment unless `REPRO_PIN=1`, which builds `orig_venv` with the original's pins (`numpy==1.26.4`, `scikit-learn==1.4.1`) for the original side. `env_ok` catches drift; the Nov 28 run had it false (up to 0.009 off) without pins.

1. `run_orig.py`: the notebook pipeline for `irt` and `correct.` clustering over 5 seeds, with the original cluster-size-weighted estimate and an unweighted one. Also dumps the response matrix to `work/`.
2. `run_ours.py`, on the same matrix:
   - `helpers`: our `_kmeans_anchors` under the original protocol (cluster on train models, evaluate on test models).
   - `full_all_models`: `tiny_benchmarks_budgets(method="clustering")` on all 395 models.
   - `full_test_models`: the same on the 100 test models only, which is how the benchmark uses it.
   - `--our-irt-scenarios ...`: our IRT variant. Off by default because `_fit_irt` uses finite-difference gradients.
3. `compare.py`: writes `result.json` and `report.md`.

## Reading the result

- `env_ok`: the original pipeline reproduces the notebook numbers. If false, the comparison is not trustworthy (data or version problem).
- `match_clustering`: ours vs orig, both unweighted. Tests our clustering in isolation.
- `match_method`: our clustering + cluster-share weights (`helpers_weighted`) vs the original weighted estimate, both under the original train/test protocol. This is the headline check.
- `full_all_models` / `full_test_models`: our method as the benchmark calls it. Different protocol from the original, so informational only.
- Gap between `orig_correct_weighted` and `orig_correct_unweighted` = the effect of missing anchor weights.

Expected issues from reading the code, before running:
- Ours averaged anchor scores uniformly; the original weights each anchor by its cluster's share of items. Fixed: the full method now scales anchor scores by cluster share. `helpers` stays unweighted on purpose.
- Ours clusters without the MMLU subscenario balance weights.
- Our IRT embedding has a D-dim difficulty per item; the original uses D discriminations + 1 scalar difficulty, fitted with a modified `py-irt`.
- `_binarize` thresholds at the mean, so continuous scores (TruthfulQA mc2) are changed before clustering; the original uses them as is.
