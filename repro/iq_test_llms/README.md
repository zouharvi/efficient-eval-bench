# IQ Test for LLMs (Factor Analysis): blocked

Paper: arXiv:2507.20208, now titled "From Benchmarks to Skills: Low-Rank Factors for LLM Evaluation" (v1 2025-07-27, v2 2026-06-11).
Ours: `efficient_eval_bench/methods/iq_test_llms.py`.

## Why blocked

- The code URL in `STATUS.toml`, https://github.com/AviyaMn/llm_evaluation_using_skills, returns 404 (checked 2026-12-03 via the web and the GitHub API). The author's account has no public repository for this paper.
- Neither PDF version nor the arXiv TeX source links to code or data. The paper says "We release our code, leaderboard, analytical matrices, and tools" (`tacl2021_for_arxiv.tex:278`), but nothing has been published.
- The 60 models x 44 tasks performance matrix is not released either. The source has only figures of loadings and scores, not the matrix. So no number can be recomputed, and a headline reproduction is also impossible.

There is no `run.sh`, so `run_all.sh` skips this method. To unblock it, the repository or the performance matrix has to be published.

## Expected issues from reading the code (paper vs ours)

Paper references are to `tacl2021_for_arxiv.tex` in the arXiv source.

1. Unit of analysis. The paper factors a models x tasks matrix, with tasks as variables and models as observations (`:305`). Ours factors an items x models matrix of the proxy metric, so items are the observations and models the variables (`iq_test_llms.py:28,34`). This is the transpose, at item granularity.
2. Estimator. The paper uses Principal Axis Factoring with Varimax rotation on z-scored scores, with C=8 factors (`:305,371,385,453`). Ours uses sklearn's maximum-likelihood `FactorAnalysis` with no rotation, no z-scoring and `n_factors=3` (`:7-11,33`).
3. Selection. The paper picks k=12 (about 1.5C) tasks with the highest communalities (`NewModel` subsection). Ours goes round-robin over factors and takes the item with the highest |factor score| for each (`:38,45-52`). It uses factor scores (`fit_transform`), not loadings or communalities.
4. Reconstruction. The paper estimates theta = (Lambda_k^T Lambda_k)^-1 Lambda_k^T p_k with no intercept and reconstructs Lambda theta in z-space. Ours runs least squares on the item factor scores with an intercept, around the item means of the metric (`:65,70-72`), and copies the observed coreset scores into the prediction (`:73`).
5. Budget. Ours has k = budget // n_models (`:39,58`), so every model sees the same items, as in the paper's fixed task subset.
