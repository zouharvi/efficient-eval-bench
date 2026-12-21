# Arena-Lite

Original: https://huggingface.co/spaces/NCSOFT/ArenaLite (commit d41e291), `varco_arena/varco_arena_core/{tournament,match,elo}.py`. No GitHub repo is linked from the paper (arXiv:2411.01281).
Ours: `efficient_eval_bench/methods/arena_lite.py`.

## Target

Paper Table 2: median Spearman vs Chatbot Arena over 500 trials, 19+1 models, Arena-Hard-Auto, |X| = 50/100/250/500 prompts. Arena-Lite (gpt-4o) scores 0.905/0.940/0.960/0.970, and (gpt-4o-mini) 0.901/0.919/0.931/0.933.
**`env_ok` cannot be checked.** The numbers come from the authors' cache of all-play-all judgments (paper A.4, made with the OpenAI Batch API), and that cache is not released. Rebuilding it would take about 95k paid gpt-4o calls. Experiment 1 (the simulation) is reported only as figures, and its code is not released. `env_ok` is `null`, and the Table 2 numbers are shown for orientation only.

So the check is a differential on public judgments. The original tournament and Elo code and our implementation run on the same per-prompt scores, the same prompt subsets and the same seeds.

## What runs

Data: Arena-Hard-Auto v0.1 judgments by gpt-4-1106-preview against the gpt-4-0314 baseline (`lmarena-ai/arena-hard-auto`, pinned revision in `setup.sh`), for the 20 models in `models.txt`. The per-prompt score of a model is the mean over the two position-swapped games of {1, .75, .5, .25, 0} (`>>`, `>`, `=`, `<`, `<<` from the model's side), as in Arena-Hard's `show_result.py`. 496 prompts are common to all 20 files (X=500 therefore uses all 496). A prompt where both games errored counts as 0.5. Ground truth is the ranking by mean score over all prompts.

1. `run_orig.py`: imports `tournament.py`, `match.py` and `elo.py` from the clone. `prompts/` and `eval_utils.py` are stubbed because they pull in openai, transformers and openlimit, and none of that is used. `Match.async_comp_eval` is replaced by a score judge: P(A)=1/0/0.5 by comparing the two per-prompt scores. The original `aggregate_match_result` and `judge_winner` still run, so ties get the original's random winner. For each trial (seed 0..99) and X: `default_rng(seed).permutation` gives the first X prompts, one `Tournament.async_run` runs per prompt, then `compute_mle_elo` fits the Elo ratings. The script also computes, informationally, `compute_mle_elo` on all-play-all matches over the same prompts, and the baseline-mediated score (mean score vs gpt-4-0314 on the X prompts).
2. `run_ours.py`: `arena_lite_budgets` gets the prompts in the same permuted order with budgets X * n_models. That is exactly X full tournaments, since every model is evaluated once per prompt and ours walks the prompts in order. Component check: our `_bradley_terry` fitted on the original's recorded tournament matches.
3. `compare.py`: writes `result.json` and `report.md`.

`SMOKE=1` runs 8 models, 3 trials and X in {50, 100}. On a laptop the full run takes about 6 min for the original side, plus our side.

## Reading the result

- `match_method`: per X, the mean paired difference in Spearman (ours minus orig tournament) is within max(0.01, 2 SE). This is the headline check.
- `match_estimator`: per X, our BT fitted on the original's matches is within 0.005 Spearman of the original Elo. It tests the rating fit in isolation.
- `reproduced` means both checks pass, `partial` means one passes, `mismatch` means neither.
- `orig all-play-all`: the original Elo on every pair evaluated per prompt. Ours harvests every co-evaluated pair (see below), so with full tournaments ours should track this column, not the tournament column. The gap between the two columns is the effect of that design choice.
- `baseline-mediated` is informational only. The ground truth here is the mean score against the same baseline, so this column is favoured by construction, unlike in the paper, where the ground truth is Chatbot Arena.

## Expected issues from reading the code

1. **Battle harvesting (intentional, "Option A" in the docstring).** Ours adds a free battle against every model already evaluated on the prompt (`arena_lite.py:53-71`). With full tournaments that is every pair, i.e. 190 battles per prompt instead of the original's 19 tournament matches (`tournament.py:118-172`). So ours rates models on round-robin data, and only the choice of which model is evaluated follows the bracket.
2. **Rating fit.** The original duplicates every battle (`elo.py:17`) and fits sklearn `LogisticRegression(fit_intercept=False)` with the default C=1 L2 penalty on log(10)-scaled features (`elo.py:37-40`). Ours fits a MAP BT with l2=1e-2 (`arena_lite.py:122`), then maps the ratings to the score scale with a non-negative slope (`:150`). That mapping keeps the ranking unchanged, so it doesn't affect Spearman.
3. **Ties.** In the original, a tie picks a random winner to advance (`match.py:210`). But the logged battle that the Elo is fitted on records `"winner": "A" if prob_a > prob_b else "B"` (`tournament.py:94`), so every tie counts as a win for position B. Ours scores ties 0.5/0.5 (`arena_lite.py:66-70`) and advances a random winner (`:110`). Per-prompt scores take 9 levels, so ties are common.
4. **Bracket.** The original appends the byes after shuffling and pairs the first half against the reversed second half (`tournament.py:44,53,124-126`), so byes always meet real models in round 1. Ours shuffles the byes in with the models and pairs neighbours (`arena_lite.py:81-82`), so bye-vs-bye pairs can occur. The distribution of round-1 pairings differs, but every model is still evaluated once per prompt.
5. **Budget and prompt order.** Ours stops mid-tournament when the budget runs out (`arena_lite.py:85,99`) and walks prompts in data order (`:113`), with no sampling of prompts. The original always plays complete tournaments on every prompt it is given (`manager.py:150-186`). The harness hands ours a pre-permuted order and whole-tournament budgets, so neither difference is exercised here.
6. The original runs the tournaments concurrently with `asyncio.gather` (`manager.py:186`). The harness awaits them one after another so the random stream is reproducible. The outcome distribution is unchanged.
