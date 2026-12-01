import math

import numpy as np

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget, subset_scores


def syrs_bandit_budgets(data: Data, budgets: Budgets, seed: int = 0, **kwargs) -> ModelScoresAtBudget:
    """Synchronized Successive Rejects (SySRs).

    Algorithm 1 from Lyu et al. (2026):
    'Cutting LLM Evaluation Costs with SySRs: A Bandit Algorithm that Provably Exploits Model Similarity'

    Splits the evaluation budget across K - 1 phases, evaluating remaining active
    models on synchronized batches of queries drawn uniformly without replacement,
    eliminating the worst arm at each phase.
    """
    rng = np.random.default_rng(seed)
    models = list(data[0]["scores"].keys())
    n_models = len(models)
    n_items = len(data)

    results: ModelScoresAtBudget = []
    log_K = 0.5 + sum(1.0 / i for i in range(2, n_models + 1)) if n_models > 1 else 1.0

    for budget in budgets:
        if n_models <= 1:
            k_items = min(budget, n_items)
            results.append({m: subset_scores(data, m, range(k_items)) for m in models})
            continue

        active_models = list(models)
        eliminated: list[str] = []
        evaluated_items = {m: [] for m in models}
        item_pool = list(range(n_items))
        rng.shuffle(item_pool)
        pool_idx = 0
        n_prev = 0
        spent = 0

        for k in range(1, n_models):
            # Formula: nk = ceil((1 / log_K) * (budget - n_models) / (n_models + 1 - k))
            if budget > n_models:
                nk = math.ceil((1.0 / log_K) * (budget - n_models) / (n_models + 1 - k))
            else:
                nk = 1
            nk = max(n_prev + 1, min(n_items, nk))
            delta_n = nk - n_prev

            if pool_idx + delta_n > n_items:
                delta_n = max(0, n_items - pool_idx)
            delta_n = min(delta_n, max(0, (budget - spent) // len(active_models)))

            phase_items = item_pool[pool_idx : pool_idx + delta_n]
            pool_idx += delta_n
            n_prev = pool_idx

            for m in active_models:
                evaluated_items[m].extend(phase_items)
            spent += len(phase_items) * len(active_models)

            if len(active_models) > 1 and evaluated_items[active_models[0]]:
                means = {m: float(np.mean([data[idx]["scores"][m] for idx in evaluated_items[m]])) for m in active_models}
                worst_m = min(active_models, key=lambda m: means[m])
                active_models.remove(worst_m)
                eliminated.append(worst_m)

        # budget left by phases capped at n_items: give it to the least-evaluated models,
        # survivors first; each model's items stay a prefix of the shared pool
        priority = active_models + eliminated[::-1]
        counts = np.array([len(evaluated_items[m]) for m in priority])
        counts = _water_fill(counts, n_items, budget - spent)
        for m, c in zip(priority, counts):
            evaluated_items[m] = item_pool[:c]

        results.append({m: subset_scores(data, m, evaluated_items[m] or [0]) for m in models})

    return results


def _water_fill(counts: np.ndarray, cap: int, extra: int) -> np.ndarray:
    """Add `extra` units to the lowest counts (ties by order), each capped at `cap`."""
    counts = counts.copy()
    while extra > 0:
        open_idx = np.where(counts < cap)[0]
        if len(open_idx) == 0:
            break
        low = counts[open_idx].min()
        at_low = open_idx[counts[open_idx] == low]
        above = counts[open_idx][counts[open_idx] > low]
        step = int((above.min() if len(above) else cap) - low)
        if step * len(at_low) <= extra:
            counts[at_low] += step
            extra -= step * len(at_low)
        else:
            q, r = divmod(extra, len(at_low))
            counts[at_low] += q
            counts[at_low[:r]] += 1
            extra = 0
    return counts
