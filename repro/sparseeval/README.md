# SparseEval

Original: https://github.com/taolinzhang/SparseEval (commit `0b1030694a6ecfd67e4eea91368d15ffb2b1b69d`), `SparseEval/methods/gd_cluster_mlp.py` (main method), `gd_cluster_linear.py` (linear-GD aggregator).
Data: released score matrices from https://huggingface.co/datasets/iridescentttt/SparseEval_preprocess_data (6 Open LLM Leaderboard benchmarks, ~5000 models each, ~620 MB).
Ours: `efficient_eval_bench/methods/sparseeval.py` (`"SparseEval"`).

Target: Table 1 of arXiv:2602.07909, SparseEval at 100 anchors, MAE % / tau:
ARC 1.165 / 0.917, GSM8K 1.619 / 0.936, HellaSwag 0.827 / 0.918, MMLU 0.842 / 0.908, TruthfulQA 1.027 / 0.931, Winogrande 1.027 / 0.897.
`stat.py` averages 10 runs, so these are taken as means over 10 runs of `gd_cluster_mlp.py <ds> 100`.

## What runs

The original repo has no requirements file. With `REPRO_PIN=1`, `orig_venv` gets CPU `torch==2.5.1`, `numpy==1.26.4`, `scikit-learn==1.5.2`, `scipy==1.13.1`, `tqdm`, `matplotlib` (our choice; needs Python <= 3.12). Without it, the active environment must have torch.
The `.pt` files are loaded with `torch.load(weights_only=True)` everywhere (the original's `weights_only=False` is overridden), because they are untrusted pickles.

1. `run_orig.py prepare <ds>`: `.pt` to `work/<ds>.npz` plus the original's model permutation (`default_rng(42)`).
2. `run_ours.py select <ds>`: our `sparseeval_budgets` imported unchanged, run on the **training models** of the original split (metric = score), 5 seeds. Anchors are read from the returned `items`. Our RidgeCV aggregator (`sparseeval.py:96`, transcribed, one line) is then fitted on the training models and applied to the 200 test models, since our interface cannot predict for models outside `data`. Also runs ours as the benchmark calls it on all models and on test models only (informational).
3. `run_orig.py run <ds>`: imports `gd_cluster_mlp.py` and calls its `main()` unchanged (10 runs, CPU), wrapping `generate_anchors_mlp_high` / `gradient_descent_mlp_evaluation` only to record anchors and split. Then, on the same split, the original's linear-GD aggregator on the original anchors (10 sets), and the original MLP and linear GD on our seed-42 anchors (5 repeats each).
4. `run_ours.py cross <ds>`: our RidgeCV on each of the original's 10 anchor sets.
5. `compare.py`: `result.json`, `report.md`.

The six datasets run in parallel, `THREADS` (default 5) torch/BLAS threads each. `SPARSEEVAL_DATASETS="arc gsm8k"` restricts the set.
Expected runtime on a 32-core CPU box: 2–4 h, dominated by the original's MLP training (10 x (10 x 2000 proxy + up to 20000 final epochs) per dataset, on ~4600–6300 training models). Ours takes minutes per dataset. Memory: a few GB per process (MMLU is 14042 items x ~5000 models).

## Reading the result

- `env_ok`: the original's 10-run mean is within max(0.15 pp, 2 sd) MAE and max(0.02, 2 sd) tau of Table 1. If false, nothing else is trustworthy for that dataset. The paper ran on GPU and states lr 6e-4; the code uses 5e-4.
- `match_method` (headline): ours (our selection + RidgeCV) vs the original (its selection + MLP) under the original's train/valid/test split. Tolerance declared before running: max(0.3 pp, 2 sd of the original) MAE and max(0.02, 2 sd) tau.
- `aggregator_cost_mae_ridge_minus_mlp`: answers the AUDIT_REPORT question of what replacing the MLP by RidgeCV costs. Paired on identical anchor sets (the original's 10). Positive = RidgeCV worse. `aggregator_cost_mae_lineargd_minus_mlp` is the same for the original's own linear baseline (paper Fig. 4 claims MLP > linear, without numbers).
- `selection_effect_mae_ours_minus_orig` / `match_selection`: aggregator held fixed (original MLP), our anchors vs the original's. Isolates our selection.
- Anchor Jaccard: ours vs orig, compared with orig vs orig across its 10 runs (which differ only through torch randomness, and random init on MMLU/Winogrande).
- `ours_full_*`: our method as the benchmark calls it, with metric = score on the evaluated models. Both the selection and the RidgeCV fit see the true means of the models being scored, so these are optimistic and informational only.

What this does not test: the benchmark setting, where there are no training models with paid scores and the fit uses a separate free metric (`scores_metrics`). That protocol has no counterpart in the original.

## Expected issues from reading the code

Ranked by likely effect on MAE / tau. orig = `SparseEval/methods/gd_cluster_mlp.py`, ours = `efficient_eval_bench/methods/sparseeval.py`.

1. **Final aggregator** (intentional simplification, AUDIT_REPORT class A): ours:96 RidgeCV (alphas 1e-4..1e2, with intercept). orig:195-245 4-layer MLP (128-64-32, GELU, dropout 0.1, sigmoid), Adam 5e-4, up to 20000 epochs, early stopping on 200 validation models (both loss and tau must improve, patience 30 checks of 500 epochs). Quantified by `aggregator_cost_*`.
2. **Protocol** (intentional adaptation): ours:38-39, 96-97 fits on the free metric of the evaluated models themselves and applies to their paid anchor scores. orig:296-313 trains on ~4600 other models with true scores, validates on 200 and tests on 200. Not expressible in our interface; the harness re-creates the split around our function.
3. **Refinement proxy** (unclear, adaptation): ours:68-72 closed-form ridge, lambda 1e-4, **no intercept**. orig:146-147 proxy MLP trained 2000 epochs per step. AIS: ours:85 `|w_i * S_i.e|`, which at the ridge optimum equals `lambda * w_i^2` (normal equations), so it ranks like `|w_i|`. That matches orig:157 (mean abs input gradient) for a linear proxy but not for the MLP.
4. **CIS uses uncentered scores** (likely bug vs the original): ours:80 `|S_j . e|` on raw scores. orig:168-169 uses `Y - 0.5`. Together with the intercept-free proxy (residuals not mean zero), ours favours items with high mean scores.
5. **Initialization**: orig:116-120, 133-135 uses random init for MMLU and Winogrande and k-means elsewhere. Ours:49-53 always uses k-means. orig k-means runs on L2-normalised ±1 item vectors of **all** models including test models (orig:65-71, 319; a transductive leak in the original). Ours uses raw scores; for binary data this gives the same geometry. Duplicate centroids: orig fills them randomly (129-132), ours with the lowest-index items (55-57).
6. **Refinement steps**: ours:15 default 20, orig:273 10.
7. orig internal: paper §5.1 says lr 6e-4, code uses 5e-4 (orig:269). All 10 runs of `main()` use the same split (seed 42, orig:299), so the original's sd reflects only torch randomness, not split variance.
