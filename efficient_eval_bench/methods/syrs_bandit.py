import numpy as np

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget, subset_scores


def syrs_bandit_budgets(data: Data, budgets: Budgets, seed: int = 0, **kwargs) -> ModelScoresAtBudget:
    """Synchronized Successive Rejects (SySRs), Lyu et al. (2026), as in the original `bai_algs.py`.

    All active models share one random item sequence; phase k extends it to nk[k] items and eliminates
    the model with the lowest mean. The schedule is the SR schedule with the original's reallocation of
    budget from phases capped at the number of items. Ties are broken by model order.
    """
    rng = np.random.default_rng(seed)
    models = list(data[0]["scores"].keys())
    n_models = len(models)
    n_items = len(data)
    Y = np.array([[item["scores"][m] for item in data] for m in models], dtype=float)

    results: ModelScoresAtBudget = []
    for budget in budgets:
        item_pool = np.arange(n_items)
        rng.shuffle(item_pool)
        if n_models <= 1:
            k_items = min(budget, n_items)
            results.append({m: subset_scores(data, m, item_pool[:k_items]) for m in models})
            continue

        nk = _syrs_schedule(int(budget), n_models, n_items)
        _, _, n_seen, _ = _successive_rejects(Y, item_pool, nk)
        results.append({m: subset_scores(data, m, item_pool[: max(1, n_seen[i])]) for i, m in enumerate(models)})

    return results


def _successive_rejects(Y: np.ndarray, item_pool: np.ndarray, nk: np.ndarray):
    """Returns (active, eliminated in order, items seen per model, items spent); `bai_algs.py:778-818`."""
    n_models = Y.shape[0]
    max_tasks = min(Y.shape[1], int(nk[-1]))
    sums = np.zeros(n_models)
    counts = np.zeros(n_models, dtype=int)
    active = np.ones(n_models, dtype=bool)
    eliminated: list[int] = []
    task_idx = 0
    for t in range(1, n_models):
        extra = int(nk[t] - nk[t - 1])
        if extra > 0 and task_idx + extra <= max_tasks:
            phase = item_pool[task_idx : task_idx + extra]
            sums[active] += Y[np.ix_(active, phase)].sum(axis=1)
            counts[active] += extra
            task_idx += extra
        means = np.where(active, sums / np.maximum(counts, 1), np.inf)
        worst = int(np.argmin(means))
        active[worst] = False
        eliminated.append(worst)
    return np.flatnonzero(active).tolist(), eliminated, counts, int(counts.sum())


def _syrs_schedule(budget: int, n_models: int, n_items: int) -> np.ndarray:
    """Cumulative items per phase, `bai_algs.py:767-776`."""
    if budget < n_models:
        return np.zeros(n_models, dtype=int)
    logbar = 0.5 + (1 / np.arange(2, n_models + 1)).sum()
    phases = np.arange(1, n_models)
    nk = np.ceil((budget - n_models) / logbar / (n_models + 1 - phases)).astype(int)
    nk = np.r_[0, np.maximum.accumulate(nk)]
    return _reallocate(budget, nk, n_items, n_models)


def _reallocate(budget: int, nk_original: np.ndarray, n_items: int, n_arms: int) -> np.ndarray:
    """Moves budget from phases capped at n_items to the earlier ones, `_reallocate_budget_across_rounds`."""
    nk_current = nk_original.copy().astype(float)
    num_rounds = len(nk_original)
    saturated: set[int] = set()
    for _ in range(num_rounds):
        newly = {t for t in range(1, num_rounds) if t not in saturated and nk_current[t] > n_items}
        if not newly:
            break
        saturated.update(newly)

        total_weighted = 0.0
        boundary = 0.0
        for t in range(1, num_rounds):
            if t not in saturated:
                total_weighted += (nk_original[t] - nk_original[t - 1]) * (n_arms - t + 1)
        for t in sorted(saturated):
            if t > 1 and (t - 1) not in saturated:
                boundary += n_items * (n_arms - t + 1)
                total_weighted -= nk_original[t - 1] * (n_arms - t + 1)
        first_saturated = n_items * n_arms if min(saturated) == 1 else 0.0

        if total_weighted == 0:
            break
        alpha = (budget - first_saturated - boundary) / total_weighted
        for t in range(1, num_rounds):
            if t not in saturated:
                nk_current[t] = nk_original[t] * alpha

    for t in saturated:
        nk_current[t] = n_items
    return np.maximum.accumulate(np.ceil(nk_current).astype(int))
