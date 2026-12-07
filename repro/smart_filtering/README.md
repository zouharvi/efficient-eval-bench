# SMART Filtering

Original: https://github.com/facebookresearch/ResponsibleNLP/tree/main/SMART-Filtering (commit 0ec714e), `filtering/main.py` and the step classes it calls.
Ours: `efficient_eval_bench/methods/smart_filtering.py` ("SMART Filtering").

Target: Table 1 and Table 3 of the NAACL 2025 paper (https://aclanthology.org/2025.naacl-long.235.pdf).
- Table 1: ARC 3530 -> 1097, MMLU 14042 -> 8000, CommonsenseQA 1221 -> 802 items, plus % removed per step (easy / data contaminated / similar / prefiltering).
- Table 3: Pearson correlation between ChatBot Arena Elo and model accuracy on the full set / the SMART subset (ARC 0.783 / 0.845, MMLU 0.764 / 0.776, CSQA 0.666 / 0.660),
  and Kendall tau between the full and SMART rankings of all tested models (0.951 / 0.978 / 0.965).
- Table 4 random baseline (same size as SMART): Pearson 0.774 / 0.767 / 0.659.

## What runs

Data: the released per-model outputs (correctness and per-choice probabilities of 29-30 models), the question-removed data-contamination runs and the
sbert kNN cosine files, shipped as git-lfs zips in `results/` (~340 MB, ~740 MB unpacked). `setup.sh` fetches them with `git lfs fetch` and copies the objects
by oid (no `git lfs install`), checks the sha256 and unpacks into `data/results/` with a path check. Nothing calls an LLM; no GPU.

1. `run_orig.py`: imports the original classes from `orig/SMART-Filtering/filtering` with each dataset's config (paths made absolute) and runs `main.py:31-106`
   for seed 10 (what every class seeds in `__init__`, i.e. the released run) and seeds 0-9 (global `random` reseeded after the classes are built).
   The accuracy / Kendall / Pearson part (`main.py:116-205`) is transcribed and run on the csvs for the released index files and the seed-10 rerun.
   It also records the full easy-flagged set (`filter_easy` with `random.random() == 1`) and dumps correctness, p(gold) and sbert embeddings to `work/<ds>.npz`.
2. `run_ours.py`: builds `Data` with the tested models, `scores` = correctness, one metric, and calls `smart_filtering_budgets` with
   budget = |SMART subset| x n_models, so ours returns as many items as the original keeps. Variants:
   - `sbert_pgold` (headline): metric = probability on the gold answer (what the original's easy filter thresholds), `embedding` = the released sbert vectors.
   - `noemb_pgold`: no embedding, so ours falls back to the metric vector across models, which is how the benchmark calls it on real data.
   - `sbert_correct`: metric = correctness.
3. `compare.py`: recomputes Pearson / tau for every subset from the matrices with `meta.py` (checked against the csv transcription), plus 200 random subsets
   of the same size; writes `result.json` and `report.md`.

`SMOKE=1` runs ARC and CommonsenseQA with 3 seeds (~8 min on a Mac). Full run: original filtering ~30-60 s per seed and dataset (SequenceMatcher on the kNN lists dominates),
so ~15-25 min for 3 datasets x 11 seeds. Our side: CSQA ~5 s, ARC 15-125 s per variant (Mac), MMLU estimated 1-2 h, so MMLU runs only `sbert_pgold`
unless `SF_MMLU_ALL_VARIANTS=1`. Peak memory ~3 GB (MMLU 12.6k x 12.6k similarity matrix).

## Reading the result

- `env_ok`: the original code on the released outputs reproduces Table 1 (kept size within 5%, each step within 1pp) and Table 3
  (within max(0.02, 2sd over seeds)). `released = rerun` is the Jaccard between the released index file and the seed-10 rerun (1.0 = identical).
- `match_method`: ours (`sbert_pgold`) vs the original seed-10 subset at the same size, Kendall tau and subset Pearson within max(0.02, 2sd over seeds).
  Both must hold per dataset; `reproduced` = all datasets, `partial` = some, `mismatch` = none, `blocked` if `env_ok` is false.
- `random tau / pearson` is the yardstick: a method that does not beat random at the same size adds nothing over random subsampling.
- `easy share`: fraction of the subset that the original flags as easy (all 7 filter models right with p > 0.8). The original keeps ~10% of those by design.

## Expected issues from reading the code

1. Easy filter inverted in scale. Original: an item is easy if every filter model is correct with p(gold) > 0.8 (`filtering_easy.py:39-57`), and 90% of easy items
   are removed (`:62`), 64% of ARC. Ours: removes the top 10% of items by mean metric over all models (`smart_filtering.py:31-35`), so most easy items stay
   candidates. Expect ours' subsets to be much easier than the original's.
2. No data-contamination step (`filtering_data_contamination.py:20-45`, question-removed runs) and no prefiltering (anomalous subsets, exact duplicates,
   `pre_filtering.py:16-65`). These need inputs our `Data` does not have; intentional omission, but MMLU loses `moral_scenarios` in the original and not in ours.
3. Similarity: original uses sbert kNN distances with a threshold at the first KDE peak (`filtering_similar_examples.py:157-175`), skips pairs that are
   >0.8 SequenceMatcher-similar as symbolic variants (`:31-52`, `:147`) and drops a random half of each cluster (`:101`). Ours: greedy, fixed cosine
   similarity 0.95, the higher-std item wins (`smart_filtering.py:44-57`).
4. Ranking and budget: the original produces one fixed subset with no order. Ours orders candidates by std of the metric across models (`:45-46`) and takes
   the top k (`:74`), so at a fixed size ours selects discriminative items, an IRE-like criterion the paper compares against (Table 4/5), not SMART.
5. Without an embedding, ours deduplicates on the metric vector across models (`:40`), i.e. items with proportional score profiles, not similar questions.
6. Cost: `candidate_indices.index` inside the loop (`:54`) and `real_idx not in kept_indices` (`:63`) make the dedup O(n^3); fine for ARC/CSQA, slow on MMLU.
7. `seed` is unused (`:12`); ours is deterministic. Only the first metric key is used (`:26`).
8. CommonsenseQA prefiltering: the paper lists 0.16%, the rerun removes 0 exact duplicates and still reproduces the released 802 items exactly.
9. Data quirk (both sides): ~114 ARC questions have numeric answer labels (1-4); the released outputs mark them wrong for every model. Kept as is.
