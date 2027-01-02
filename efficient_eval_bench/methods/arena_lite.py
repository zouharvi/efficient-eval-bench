import numpy as np

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget, subset_scores


def arena_lite_budgets(data: Data, budgets: Budgets, seed: int = 0, **kwargs) -> ModelScoresAtBudget:
    """Arena-Lite: Efficient LLM Evaluation via Tournament-Based Direct Comparisons.

    Algorithm based on Son et al. (EMNLP 2024):
    'Arena-Lite: Efficient and Reliable Large Language Model Evaluation via Tournament-Based Direct Comparisons'

    Conducts single-elimination tournament brackets across evaluation prompts to rank models.
    Fair budget accounting & 0-cost battle harvesting (Option A):
    1. Evaluating a model on a prompt for the first time incurs 1 budget unit.
    2. Whenever a model is evaluated on a prompt, it automatically battles against all other
       models already evaluated on that prompt for 0 additional generation cost.
    3. Tournament winners advance to subsequent rounds.
    4. Ranks by Bradley-Terry ratings fitted on all battles, mapped to the score scale (see _snapshot).
    """
    rng = np.random.default_rng(seed)
    models = list(data[0]["scores"].keys())
    n_models = len(models)
    n_items = len(data)

    scores_mat = np.array([[item["scores"][m] for m in models] for item in data], dtype=float)
    costs_arr = np.array([item["cost"] for item in data], dtype=float)

    wins = np.zeros(n_models, dtype=float)
    matches = np.zeros(n_models, dtype=float)
    pair_wins = np.zeros((n_models, n_models), dtype=float)
    evaluated_per_item = [set() for _ in range(n_items)]
    model_scores = [[] for _ in range(n_models)]
    model_items = [[] for _ in range(n_models)]
    current_cost = 0.0

    sorted_budgets = sorted(set(budgets))
    results_map = {}

    bracket_size = 1 << int(np.ceil(np.log2(n_models)))
    n_byes = bracket_size - n_models

    item_idx = 0
    budget_idx = 0

    def evaluate_model_on_item(m: int, item: int):
        nonlocal current_cost
        if m in evaluated_per_item[item]:
            return
        current_cost += costs_arr[item]
        model_scores[m].append(scores_mat[item, m])
        model_items[m].append(item)

        # Automatic 0-cost battles against all co-evaluated models on this item
        s_m = scores_mat[item, m]
        for other in evaluated_per_item[item]:
            s_other = scores_mat[item, other]
            matches[m] += 1
            matches[other] += 1
            if s_m > s_other:
                wins[m] += 1.0
                pair_wins[m, other] += 1.0
            elif s_other > s_m:
                wins[other] += 1.0
                pair_wins[other, m] += 1.0
            else:
                wins[m] += 0.5
                wins[other] += 0.5
                pair_wins[m, other] += 0.5
                pair_wins[other, m] += 0.5

        evaluated_per_item[item].add(m)

    while budget_idx < len(sorted_budgets):
        target_budget = sorted_budgets[budget_idx]

        if current_cost >= target_budget or item_idx >= n_items:
            results_map[target_budget] = _snapshot(data, models, model_items, pair_wins)
            budget_idx += 1
            continue

        participants = list(range(n_models)) + [-1] * n_byes
        rng.shuffle(participants)

        current_round = participants
        while len(current_round) > 1 and current_cost < target_budget:
            next_round = []
            for i in range(0, len(current_round), 2):
                m1 = current_round[i]
                m2 = current_round[i + 1] if i + 1 < len(current_round) else -1

                if m1 == -1 and m2 == -1:
                    next_round.append(-1)
                elif m1 == -1:
                    next_round.append(m2)
                elif m2 == -1:
                    next_round.append(m1)
                else:
                    evaluate_model_on_item(m1, item_idx)
                    if current_cost < target_budget:
                        evaluate_model_on_item(m2, item_idx)

                    s1 = scores_mat[item_idx, m1]
                    s2 = scores_mat[item_idx, m2]

                    if s1 > s2:
                        next_round.append(m1)
                    elif s2 > s1:
                        next_round.append(m2)
                    else:
                        next_round.append(m1 if rng.random() < 0.5 else m2)
            current_round = next_round

        item_idx += 1

    for b in sorted_budgets:
        if b not in results_map:
            results_map[b] = _snapshot(data, models, model_items, pair_wins)

    return [results_map[b] for b in budgets]


def _bradley_terry(pair_wins: np.ndarray, l2: float = 1e-2) -> np.ndarray:
    """MAP Bradley-Terry ratings from pair_wins[i, j] = wins of i over j (ties as 0.5 each)."""
    from scipy.optimize import minimize
    from scipy.special import expit, log_expit

    n = len(pair_wins)

    def nll_grad(r):
        d = r[:, None] - r[None, :]
        nll = -np.sum(pair_wins * log_expit(d)) + 0.5 * l2 * np.sum(r**2)
        g = pair_wins * expit(-d)
        return nll, -(g.sum(axis=1) - g.sum(axis=0)) + l2 * r

    return minimize(nll_grad, np.zeros(n), jac=True, method="L-BFGS-B").x


def _snapshot(data: Data, models: list[str], model_items: list[list[int]], pair_wins: np.ndarray) -> dict:
    """Bradley-Terry ratings on all battles, mapped to the score scale by a weighted linear fit
    (slope >= 0, so the ranking is the ratings') of each model's observed mean on its rating."""
    ratings = _bradley_terry(pair_wins)
    n_obs = np.array([len(it) for it in model_items], dtype=float)
    obs_mean = np.array([np.mean([data[j]["scores"][m] for j in it]) if it else 0.0 for m, it in zip(models, model_items)])
    if n_obs.sum() == 0:
        est = np.full(len(models), 0.5)
    else:
        w = n_obs / n_obs.sum()
        r_bar, y_bar = np.sum(w * ratings), np.sum(w * obs_mean)
        var_r = np.sum(w * (ratings - r_bar) ** 2)
        slope = max(0.0, np.sum(w * (ratings - r_bar) * (obs_mean - y_bar)) / var_r) if var_r > 1e-12 else 0.0
        est = y_bar + slope * (ratings - r_bar)
    return {
        m: {**subset_scores(data, m, model_items[i]), "estimate": float(est[i])}
        for i, m in enumerate(models)
    }
