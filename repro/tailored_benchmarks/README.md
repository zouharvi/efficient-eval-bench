# TailoredBench

Original: https://github.com/marvelcell/TailoredBench (commit e33061e), `experiments/score_cc_set.py`, `models/`, and a modified `scikit-learn-extra` (CLARA with a fixed G-set).
Ours: `efficient_eval_bench/methods/tailored_benchmarks.py` ("Tailored Benchmarks").

Target: Table 1 of arXiv:2502.13576 (ACL 2025), TailoredBench at 30 inference counts (N-set 30 = G-set 10 + 20, `main.py` defaults), MAE / Kendall tau over the target models:
ARC Challenge 0.028 / 0.756, Hellaswag 0.018 / 0.913, GSM8K 0.033 / 0.863.
Winogrande and POPE are in the paper but their data is not in the repo, so they are not tested.

## What runs

Data: `orig/BenchmarkDatasets/*` (plain git files, a fixed source/target model split). ARC and Hellaswag are pickled object arrays; they are read with a restricted unpickler that only allows `numpy` array reconstruction (`run_orig.py:SafeUnpickler`), never `allow_pickle=True`.
`setup.sh` compiles the modified Cython helpers in place (`build_ext --inplace`, needs Cython, setuptools and a C/C++ compiler); nothing is installed. With `REPRO_PIN=1` the original side runs in `orig_venv` (numpy 1.26.4, scipy 1.13.1, scikit-learn 1.5.2).

1. `run_orig.py`: loads the data and computes the correctness matrices and true scores with the original `DataProcessor`, then calls the original `score_dynamic_source_models_selection` once per (dataset, run) with `num_runs=1, num_processes=1` (joblib runs in-process), after `np.random.seed(run)`. The original's CLARA uses `random_state=None`, so this seeding is ours; the paper's runs are not seeded. The G-set, the number of native source models, each target's source models and N-set are recorded by wrapping the original functions. `torch` (only `cuda.device_count()`) and `utils.file_utils` (pandas/Excel output, never called) are stubbed.
2. `run_ours.py`, on the same matrices (source and target models in one `Data`; `scores` = `metric` = the original's correctness, i.e. gold-option probability for ARC/Hellaswag), budget 30 items per model, seeds = runs:
   - `default`: as the benchmark calls it (`g_frac=0.5`, G-set 15).
   - `g10`: `g_frac=1/3`, G-set 10 as in the original.
   - `orig_sets`: `g10`, with `_kmedoids` patched to return the original's G-set and each target's original N-set from the same run. What remains different is the choice of source models and the clipping.
3. `compare.py`: writes `result.json` and `report.md`.

`SMOKE=1` runs GSM8K with 2 runs. `TB_RUNS` (default 10; the paper uses 100), `TB_WORKERS` (default all cores), `TB_DATASETS`.
Runtime (smoke on a loaded laptop, 1 core per job): one original run takes ~150 s CPU on GSM8K and ~15 min wall on ARC and Hellaswag (CLARA with 10 draws of 750 items per target model); ours ~30 s per job on GSM8K/ARC and ~5 min on Hellaswag (one 6000x6000 distance matrix per model). Hellaswag needs ~1 GB per worker. 10 runs on 16 cores: roughly 1 h in total.

## Reading the result

- `env_ok`: original code within max(0.01, 2 sd) MAE and max(0.02, 2 sd) tau of Table 1 on each dataset. Lenient on purpose: other machines, library versions, unseeded runs. If false, status is `blocked`.
- `match_method`: `default` vs orig, within max(0.003, 2 SE) MAE and max(0.02, 2 SE) tau, on every dataset.
- `g10` isolates the G-set size; `orig_sets` (paired by run) isolates set selection from source selection and estimation. `max est diff` is the largest per-model estimate difference.
- `reproduced` = `match_method` on all datasets; `partial` = some variant matches somewhere; `mismatch` = none.
- Hellaswag uses `gt_label.npy` (the config points to `gt_label_acl.npy`, which is not released, `config/settings.py:35`), first 6000 items. A Hellaswag-only `env_ok` failure is likely this.

## Expected issues from reading the code

1. G-set size: ours `k_g = round(k * g_frac)` with `g_frac=0.5` (`tailored_benchmarks.py:29,45`), i.e. 15 of 30; the original uses 10 of 30 (`main.py` `--num_cc_set 10`, `point_counts + num_cc_set = N-set`).
2. N-set: the original's N-set contains the G-set as fixed medoids and adds 20 (`prediction.py:53-62`, `_k_medoids.py:681-685`, swap skips `i < len_cc_set` in `_k_medoids_helper.pyx:37`). Ours draws 30 fresh medoids (`tailored_benchmarks.py:63`), so the G-set is not part of the N-set. With metric = score, our G-set distances use the target's metric on 15 more items.
3. Clustering: the original runs PAM swap (CLARA, random init; full data for the G-set and GSM8K, 10 draws of 750 items for ARC/Hellaswag, `settings.py:51-63`). Ours runs alternating k-medoids with random init, at most 100 iterations (`tailored_benchmarks.py:11-26`).
4. Source pool: the original selects native source models only from the source split, threshold = mean distance over all pairs, n = average over targets of the source models below it (`clustering.py:46-99`, `score_cc_set.py:151-157`). Ours has no split: neighbours come from all other models and n is averaged over all models (`tailored_benchmarks.py:56-61`). The G-set is clustered on source models only in the original (`clustering.py:20-37`), on all models in ours (`:48`).
5. Clipping: the original caps calibrated per-item correctness at 1 (`prediction.py:88`); ours does not clip (`tailored_benchmarks.py:68`).
6. Seeds: ours seeds the N-set of model i with `seed=i` (`:63`), so `seed` only changes the G-set. The original uses numpy's global RNG (unseeded in the repo).
7. Original CLARA keeps `best_score = self.inertia_` but compares `pam.inertia_` (`_k_medoids.py:714-715`), so with 10 draws the "best" draw is not reliably the lowest-cost one. Kept as is.
8. The estimator itself (Eq. 8-10, `+0.5` offset, scale by source-model item means, assignment by nearest medoid in standardized Manhattan distance) is the same on both sides (`prediction.py:66-89` vs `tailored_benchmarks.py:65-68`).
