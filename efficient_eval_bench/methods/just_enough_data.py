import functools
import math

import numpy as np
import scipy.stats

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget, subset_scores


@functools.lru_cache(maxsize=None)
def _pocock_critical(n_looks: int, alpha: float = 0.05, n_sim: int = 200_000) -> float:
    """Constant two-sided boundary c with P(max_k |Z_k| >= c) = alpha over equally spaced looks (Monte Carlo)."""
    if n_looks <= 1:
        return float(scipy.stats.norm.ppf(1.0 - alpha / 2))
    rng = np.random.default_rng(0)
    paths = np.cumsum(rng.standard_normal((n_sim, n_looks)), axis=1)
    z = paths / np.sqrt(np.arange(1, n_looks + 1))
    return float(np.quantile(np.abs(z).max(axis=1), 1.0 - alpha))


def just_enough_data_budgets(
    data: Data,
    budgets: Budgets,
    n_looks: int = 10,
    alpha: float = 0.05,
    seed: int = 0,
    **kwargs,
) -> ModelScoresAtBudget:
    """Group Sequential Testing with Adaptive Early Stopping.

    Algorithm from ICLR (2026):
    'Stop Guessing When to Stop Testing: Efficient Model Evaluation with Just Enough Data'

    Items are evaluated in batches of n_items / n_looks in a shared random order. At each look,
    a model is frozen once it is separated from every other model by the Pocock boundary
    (constant critical value for n_looks looks at level alpha).
    """
    models = list(data[0]["scores"].keys())
    n_models = len(models)
    n_items = len(data)
    batch_size = max(1, math.ceil(n_items / n_looks))
    z_crit = _pocock_critical(n_looks, alpha)
    order = np.random.default_rng(seed).permutation(n_items)

    results: ModelScoresAtBudget = []
    for budget in budgets:
        model_scores = {m: [] for m in models}
        item_indices = {m: 0 for m in models}
        active_models = set(models)
        cost = 0.0

        init_size = min(batch_size, max(1, budget // n_models), n_items)
        for m in models:
            for i in order[:init_size]:
                model_scores[m].append(float(data[i]["scores"][m]))
                cost += data[i]["cost"]
            item_indices[m] = init_size

        while active_models and cost + len(active_models) * batch_size <= budget:
            means = {m: float(np.mean(model_scores[m])) for m in models}
            stds = {m: float(np.std(model_scores[m], ddof=1)) if len(model_scores[m]) > 1 else 0.1 for m in models}
            se = {m: stds[m] / np.sqrt(len(model_scores[m])) for m in models}

            frozen = set()
            for m in list(active_models):
                separated = True
                for other in models:
                    if m == other:
                        continue
                    diff = abs(means[m] - means[other])
                    pooled_se = float(np.sqrt(se[m] ** 2 + se[other] ** 2))
                    if pooled_se > 1e-8 and diff < z_crit * pooled_se:
                        separated = False
                        break
                if separated or item_indices[m] >= n_items:
                    frozen.add(m)

            if len(frozen) == len(active_models):
                break

            active_models.difference_update(frozen)
            if not active_models:
                break

            for m in list(active_models):
                curr = item_indices[m]
                next_items = min(batch_size, n_items - curr)
                if next_items <= 0 or cost + next_items > budget:
                    active_models.remove(m)
                    continue
                for i in order[curr : curr + next_items]:
                    model_scores[m].append(float(data[i]["scores"][m]))
                    cost += data[i]["cost"]
                item_indices[m] += next_items

        results.append({m: subset_scores(data, m, order[: item_indices[m]]) for m in models})

    return results
