# Active Evaluation (duelnlg)

Original: https://github.com/akashkm99/duelnlg (commit e06f344), model-free dueling bandits in `duelnlg/duelpy/`, protocol in `duelnlg/duelpy/experiments/experiments.py`.
Ours: `efficient_eval_bench/methods/active_evaluation.py` ("Active Evaluation (Beat-the-Mean)").

Target: Table 10 of arXiv:2203.06063. It reports the annotation complexity of Uniform, BTM, RUCB, RCS and RMED on the 7 WMT datasets: WMT16 tur/ron/cze/deu-eng and WMT15 fin/rus/deu-eng.
Annotation complexity is the smallest number of human pairwise annotations after which the top Copeland system is returned in more than 190 of 200 runs, at every later step.
Example values: RMED 2028, BTM 32010 and Uniform 19479 on tur-eng.
The model-based variants (Bleurt/Electra mixing, BALD, UCB elimination) need the system outputs and GPU metric runs, so they are not tested.

## What runs

Data: the WMT15/16 relative-ranking judgment zips from statmt.org (12 MB). The row and system counts match Table 1 exactly.
Both sides run in the active environment unless `REPRO_PIN=1` is set. With it, `orig_venv` is built with our chosen versions for the original side; the original repo has no pins.

1. `run_orig.py`
   - Builds the processed pickle (labels, preference matrix) of `preprocess/prepare_data_wmt15_16.py:_prepare_data` from the judgments. The step is transcribed, without the system texts.
   - Runs `run_single_algorithm` (`experiments.py:59`) unchanged: 200 runs with seeds 42+run, using the algorithm parameters of `configs/algorithm/default_all_no_if_pl.json`.
   - Annotation complexity is computed with the original `min_sample_complexity`, on the same per-sample-complexity means as `experiments.py:summary`. `summary_transcription_ok` checks this reduction against `summary()` itself.
   - Also builds a dense item x system environment per dataset. It uses a Bradley-Terry fit to the judgments, `y = a*theta + Gumbel` floored to the dataset's tie rate, with `a` fitted so that the environment's preference matrix is close to the real one. The environment has 20k items.
   - Runs Uniform, BTM and RMED on that environment through the same `NLGFeedback`. A duel draws a random item and compares the two systems' scores on it.
2. `run_ours.py`: runs `active_evaluation_budgets` on the same environment, 200 runs.
   - Each run permutes the items.
   - Two metric settings: `noise`, where the metric is independent of the scores (model-free, the main setting), and `oracle`, where the metric equals the human score (informational).
   - The top system is the argmax of our per-model estimates, judged against the same Copeland winner as the original. Everything is evaluated on a common geometric grid of 120 annotation counts.
3. `compare.py`: writes `result.json` and `report.md`.

Runtime: about 13 core-hours in total. The original side is about 5e8 bandit steps at about 50 µs each; our side is about 1-8 s per run. Both are parallelised over runs with joblib (`AE_WORKERS`, default all cores).
Peak memory is about 1 GB. `SMOKE=1` runs tur-eng only, with 20 runs, 20k steps, and Uniform/BTM/RMED (about 1.5 min on 10 cores). `AE_DATASETS` and `AE_RUNS` restrict the run.

## Reading the result

- `env_ok`: the original on the real judgments reproduces Table 10. A cell passes if it is within max(25%, 2 bootstrap SE) of the paper value. A paper value of "> 10^6" passes if the run does not converge within our horizon. At least 80% of cells must pass. If env_ok is false, the status is `blocked`.
- `match_method`, per dataset: on the dense environment, our grid annotation complexity (noise metric) is compared with the original BTM's, within max(25%, 2 SE of the difference). `reproduced` means all datasets match, `partial` means some do, `mismatch` means none.
- The `orig env / real` columns show how faithful the environment is. A Bradley-Terry model cannot carry the real matrices' non-transitive structure, and on tur-eng it halves the gap between the top two systems (0.547 becomes 0.520), so the environment can be harder than the real data.
- The annotation units differ. Ours pays one unit per system score on one item; the original pays one unit per pairwise duel, which gives a binary or tie outcome. A score carries more information than a duel outcome, so ours can need fewer units without being the same algorithm.

## Expected issues from reading the code

1. Different feedback model. The original is a dueling bandit over pairwise judgments: `NLGFeedback.duel` samples one stored judgment for the pair (`nlg_feedback.py:140`). Ours reads absolute per-item scores and per-item metrics (`active_evaluation.py:23-31`). It cannot run on the WMT relative rankings, which is why it needs the dense environment.
2. Not Beat-the-Mean despite the name. Ours is an LUCB-style elimination on per-model means, using a pooled-std radius `c * sigma * sqrt(2 log(K+1) / n)` (`active_evaluation.py:62-70`). The radius has no time or δ term, and the active set is recomputed every batch, so eliminated models can come back. BTM estimates each arm's win rate against the working set's mean, uses a Hoeffding radius with factor 9γ⁴·2 and δ = 1/(2TK) (`beat_the_mean.py:109-113`), and permanently removes the worst arm once lower bound ≥ upper bound (`beat_the_mean.py:128-134`).
3. Ours chooses items with the metric: maximum metric variance among the active models, over the first 50 unvisited items (`active_evaluation.py:43,94`). This resembles the paper's model-based selection. The model-free original draws items uniformly at random (`nlg_feedback.py:140`).
4. `seed` is unused (`active_evaluation.py:10`). Given the item order, the method is deterministic, so run-to-run variance in the harness comes from the item permutation.
5. Confidence bounds are updated once per batch of up to max(10, min(100, K/2)) picks (`active_evaluation.py:54`), not after every comparison. With 7-16 systems the batch is 10.
6. Ours has no exploitation phase. Once one model is left active, all remaining budget goes to that model.
7. Original compatibility shims, applied in `run_orig.py`:
   - `np.bool` (`beat_the_mean.py:237`), `np.NaN` (`experiments.py:52`) and the `np.float128` type hint (`rmed.py:79`, missing on arm64) are missing in numpy ≥ 1.24 / 2.0 or on some platforms.
   - pandas ≥ 2 no longer drops string columns in `groupby().mean()`, which `experiments.py:summary` (line 280) relies on.
8. Protocol gaps in the original repo:
   - `configs/feedback/wmt_all.json` sets cze-eng to 2000 steps, which is below its Table 10 values (Uniform 10262). We use a 40k horizon.
   - `preprocess/prepare_data_wmt15_16.py:wmt16` has ron/cze/deu-eng commented out (lines 255-257 and following), but the configs use all four.
   - The BTM time horizon, which sets δ, comes from `num_steps`. We keep the config value and simulate fewer steps where Table 10 allows (wmt15: 500k horizon, 20-50k steps).
