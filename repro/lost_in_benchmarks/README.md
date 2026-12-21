# Lost in Benchmarks (PSN-IRT)

Original: https://github.com/Joe-Hall-Lee/PSN-IRT (commit 5cae95a), `train.py` (Section 5 fit), `models/PSN_IRT.py` (Table 2).
Ours: `efficient_eval_bench/methods/lost_in_benchmarks.py` (`method="psn"`).
Paper: arXiv:2505.15055 (AAAI 2026).

The released code fits PSN-IRT and nothing else. Item selection (Table 6) is not released, and neither are the arena reference ranking or the mapping from rows to model names. So Table 6 can't be checked. The harness tests the two tables the code can recompute, then compares our fit and our Fisher selection with the original's.

Targets:
- Table 2, PSN-IRT row: ACC 0.7998 / F1 0.8538 / AUC 0.8485 on `data/test.csv`. Rank stability: Kendall tau 1.0.
- Table 4: Pearson correlation between item parameters fit on 30/50/70% item subsets and the full fit. 12 values, e.g. 30% difficulty 0.9009.

Data: `data/*.csv` in the original repo (12 models x 41,871 items, binary, plain git files). No download is needed.

## What runs

1. `run_orig.py` imports the original `IRT` (train.py) and `PSN_IRT` (models/PSN_IRT.py) classes.
   - It replaces the one-hot `IRTDataset` with an index loader that builds the same one-hot tensors in the same order. The `DataLoader` shuffle and `random_split` draw the same permutations because they depend only on length and the RNG state.
   - `equivalence` runs both original `main()` functions verbatim on a 12 x 300 slice and records the max abs difference from the fast path (about 1e-7).
   - The released outputs are re-analysed: `test_predictions_psn_irt.csv` reproduces Table 2, and `item_parameters*.csv` plus `selected_item_indices_*.csv` reproduce Table 4, both to 1e-4.
   - Retrains:
     - train.py, 30 epochs, on `combine.csv` with seeds 3407 (train.py's own), 0 and 1.
     - Table 4: on the three released subsets with seed 3407.
     - Rank stability: on `part1.csv` and `part2.csv`, the two disjoint halves of all interactions.
     - Table 2: `PSN_IRT.py` main, 3 seeds, early stopping on validation F1.
2. `run_ours.py` uses the same matrix:
   - It fits `_fit_psn_irt` with seeds 0, 1 and 2 for 30 epochs, then runs `_fisher_select` on our parameters and on the original's.
   - It applies Table 4's protocol to our fit.
   - It runs `lost_in_benchmarks_budgets(..., method="psn")` end to end for k = 400 and 1000 items (Table 6 sizes).
3. `compare.py` writes `result.json` and `report.md`.

`SMOKE=1` uses 1,500 items, 2 epochs and 1-2 seeds. It only tests the pipeline: smoke numbers are not results.

Runtime: the original takes a one-hot vector of length 41,871 per interaction (dense `Linear(41871, 64)`). On GPU the whole run is about 30-60 min. CPU-only takes about 2 h per full fit, so roughly 12 h. Our side is about 40 min on CPU. Peak memory is under 2 GB. Both sides use CUDA when it is visible (train.py:13, ours :29); hide the GPU from both to stay on CPU.

## Reading the result

The 4PL model has two exact symmetries: `(a, b, theta) -> -(a, b, theta)` and `(a, c, d) -> (-a, d, c)`. Every fit is mapped to one form before comparison: harder items get lower accuracy, and the median a is positive. Table 4 also reports the raw-sign value.

- `env_ok`: all of the following hold. If not, status is `blocked`.
  - The fast loader equals the original main().
  - Table 2 retrain is within max(0.01, 2 sd).
  - Table 4 retrain has mean |diff| <= 0.1 and max <= 0.25.
  - Rank-stability tau is >= 0.9.
  - The tolerances are loose because Table 4 values are not monotone in subset size (e.g. 0.74 at 50%), so single fits move by about 0.1.
- `match_fit`: the Pearson correlation of our full-fit item parameters with the original seed-3407 fit, compared with the same correlation for the original's other seeds, minus 0.05.
- `match_formula`: our `_fisher_select` and a transcription of paper Eq. 4 at mean theta pick the same items (Jaccard >= 0.99) when given the original's parameters.
- `match_method`: for top-k Fisher selection, Kendall tau of the 12-model ranking against all items. Ours must be within max(0.061, 2 SE) of the original, and the Jaccard of ours vs orig must be within 0.1 of orig vs orig.
- `ours, canonical params`: our fit mapped to the d > c form before selection. It shows how much of the gap comes from the d < c clipping (issue 1 below).
- The Table 6 variance columns are informational. The row groups were identified from the data: the population variance of full-benchmark accuracy over rows {0,2,3,4,5,7,8,9,10,11} is 0.0434 and over {0,2,3,5,7,8,11} is 0.0010, which match the paper's "All" row exactly. The Fisher rows don't match any single theta we tried with the released parameters (selection protocol unknown).
- Status: `reproduced` if both `match_fit` and `match_method` hold, `partial` if one holds, `mismatch` if neither.

## Expected issues from reading the code

1. Fisher denominator: ours clips `d - c` to >= 1e-6 (`lost_in_benchmarks.py:164,166`), while Eq. 4 squares it. When a fit lands in the symmetric solution with d < c, every such item gets about 1e12 times the information, and the top-k is arbitrary. In smoke runs, our fit had d < c on about 98% of items; the original had d < c on 0.5%, and 0 in the released parameters.
2. Initialisation: ours uses `nn.Embedding` + zero bias (`:37,43`), which is N(0,1) per entry. The original is `Linear(n, 64)` on a one-hot input (train.py:41-53), which is U(+-1/sqrt(n)), about +-0.005 for items. The forward pass is equivalent, but the starting point is about 200x larger, and with a fixed 30 epochs, Adam and weight decay don't erase it.
3. Shuffling: ours draws one permutation and reuses it every epoch (`:65,69`). The original reshuffles every epoch (train.py:120).
4. `seed` is ignored: `lost_in_benchmarks_budgets(..., seed)` calls `_fit_psn_irt(Y)` with its default seed 0 (`:189,193`).
5. Theta for selection: ours evaluates Fisher information at the mean theta over all models (`:162`). The paper doesn't say which theta Table 6 uses, and no selection code is released.
6. `4pl_baseline` (`:105-145`) runs L-BFGS-B without a gradient on 4 x 41,871 + 12 parameters, which is infeasible at this size. It is not run. The paper's 4PL MLE baseline (Table 2, ACC 0.7211) is not tested.
7. Original-side bugs, worked around rather than reproduced:
   - `PSN_IRT.py` saves `best_model_psn_irt.pth` but reloads `best_model.pth` (:230 vs :238). The harness keeps the best state in memory.
   - The paper says early-stopping patience is 5 and the split is 60/20/20. The code uses patience 4 (:204) and an 80/20 split of an 80% train file, i.e. 64/16/20. The code is followed.
   - `PSN_IRT.py` sets no seed; the harness seeds torch.
   - `train.py` exports d = sigmoid(raw) (:194), but `PSN_IRT.py` exports d = c + (1 - c) * sigmoid(raw) (:297). Section 5 and Table 4 use train.py.
8. `_binarize` (`:185`) thresholds at the mean. On this 0/1 data it is the identity.
