# Fewer Battles, More Gain (Adaptive-Arena)

Original: https://github.com/Liuz-rui/Adaptive-Arena (commit 1fb1517), `main.py`, `selection_strategy.py` (A-optim), `model.py` (m-ELO, ELO).
Ours: `efficient_eval_bench/methods/adaptive_arena.py` ("Adaptive-Arena"), ratings from `arena_lite._bradley_terry`.

Target: the results table in `orig/README.md`, A-optim row (the variant we implement), Random as the baseline.
AUC is the original's pairwise ranking accuracy against the m-ELO fit on the full log (`utils.py:29-38`, `data/*.npy`).
Each cell averages 5 seeds (2023-2027), the 4 checkpoints (100 random + 100/200/500/1000 selected battles) and the two factors the column does not fix (dataset, Real/Simu, ELO/m-ELO).
A-optim: Chatbot 0.8880, PPE 0.8033, Real 0.8494, Simu 0.8418, ELO 0.8406, m-ELO 0.8506, Total 0.8456.

## What runs

Data: `orig/data/{Chatbot,PPE}.csv` (lmsys / PPE battle logs, 20 models each) and their ground truth `.npy`, shipped in the repo. CPU only.

1. `run_orig.py`: calls `main.adaptive_arena()` unchanged for every (dataset, Real/Simu, ELO/m-ELO, A-optim/Random, seed); `params` is set directly instead of via argv.
   `Dataset.get_sample` and `get_index` are wrapped only to log battles and the state at each A-optim step.
   Second part: item-level score matrices `C * R_star + Gumbel` (2000 items x 20 models per seed), so that pairwise comparisons on an item follow Bradley-Terry with the original's ground truth.
   The original runs on them with an oracle that uses a fresh item per battle (simulation mode, m-ELO).
2. `run_ours.py`:
   - `method`: our function on the same item matrices at budgets 2 x {200, 300, 600, 1100} (two generations per battle), AUC against the same ground truth.
   - `estimator`: our `_bradley_terry` on the original's own battle log at each checkpoint vs the original's m-ELO ratings (all m-ELO runs).
   - `selection`: at every original A-optim step (simulation runs), which pair each criterion picks from the original's state: the original recomputed (sanity, should be 1.0), our trace-reduction formula with the exact diagonal of `(I + I_S)^-1`, and exact Sherman-Morrison A-optimality on the same ridge matrix.
3. `compare.py`: writes `result.json` and `report.md`.

`SMOKE=1` runs one seed and a few configs. `AA_WORKERS` (default 8) sets parallel original runs.
Runtime: an m-ELO run takes ~110 s on one core (1000 x 50 Adam epochs), ELO ~5 s. 60 m-ELO + 40 ELO runs come to ~2 h CPU, ~15 min with 8 workers. Our side takes a few minutes, under 1 GB.

## Reading the result

- `env_ok`: the original reproduces every A-optim and Random cell of the README table within max(0.02, 2 sd over seeds). If false, status is `blocked`.
- `match_method`: our mean AUC vs the original A-optim on the same item data and the same generation cost, paired over seeds, tol max(0.01, 2 SE). `not_worse` is the one-sided version.
- `match_estimator`: our BT vs m-ELO on identical battles, tol max(0.01, 2 SE).
- `reproduced` = both match, `partial` = one, `mismatch` = neither.

## Expected issues from reading the code

1. Cost model (intentional "Option A"). Original: one battle = one fresh log entry or simulated draw (`main.py:42-48`, `dataset.py:84-92`). Ours: one budget unit per (model, item) evaluation; evaluating a model battles it for free against every model already on that item (`adaptive_arena.py:66-88`). Items are always `uneval[0]`, the first item where the pair is not complete (`:120-125`), so ours fills items one by one with all 20 models. At budget 2200 it touches ~113 items, about 21k harvested battles vs the original's 1100. Expect ours to be better at equal cost, so `match_method` fails in our favour.
2. Selection criterion. Original: exact trace of the inverse of the grounded Fisher matrix (last model removed), argmin over all pairs, one pair per step (`selection_strategy.py:72-121`). Ours: diagonal-only approximation `w (c_i^2 + c_j^2) / (1 + w (c_i + c_j))` with ridge lambda=1 (`adaptive_arena.py:100-109`), diagonal updated by its own recursion (`:141-144`), top 32 pairs per batch with stale weights (`:64,111-112`). With the item filling above, the order of the pairs hardly changes which evaluations happen.
3. Ratings during selection. Original: refits m-ELO with 50 Adam epochs after every battle (`main.py:48`, `model.py:28-51`), on the Elo scale `C = ln10/400`. Ours: one SGD step on the selected pair only, lr `0.5/sqrt(1+matches)`, in logit units (`adaptive_arena.py:136-139`); harvested battles never update `r`.
4. Final estimator. Original: unregularised m-ELO with Adam lr 0.1, which stops at its epoch count (the convergence `break` at `model.py:46-48` only leaves the one-batch inner loop). Ours: MAP BT with L-BFGS and l2=1e-2 (`arena_lite.py:122-135`), mapped to the score scale with slope >= 0 (`:138-150`). The ranking is the same up to optimiser noise.
5. Seed: `np.random.default_rng(seed)` is created and thrown away (`adaptive_arena.py:30`), so our method is deterministic and seeds only change the data.
6. Original quirks that do not affect this harness: `--is_simu` is `type=bool` (`setting.py:10`), so `--is_simu=False` on the command line still runs simulation, and the README's Real column cannot be produced from the CLI as documented (we set `params.is_simu` directly). `--seed` is `type=list`. Simulated ties come from `(1-p)^2, 2p(1-p), p^2` (`dataset.py:88`); our item data has no ties.
7. Ours never sees battle logs: the real Chatbot/PPE logs have no item-level scores for all models, so only the simulated item data supports a method-level differential.
