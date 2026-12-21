import numpy as np
import scipy.special

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def _ability_map(a, b, y, theta0=0.0, low=-4.0, high=4.0, tol=1e-6, max_iter=100) -> float:
    """MAP ability under N(0, 1), port of the original estimators.ability_estimate (D=1)."""

    def score(t):
        return -t + np.sum(a * (y - _sigmoid(a * (t - b))))

    def score_prime(t):
        p = _sigmoid(a * (t - b))
        return -1.0 - np.sum(a * a * (p * (1.0 - p)))

    theta = float(np.clip(theta0, low, high))
    for _ in range(max_iter):
        T = score(theta)
        if np.abs(T) < tol:
            return theta
        Tp = score_prime(theta)
        if not np.isfinite(Tp) or Tp == 0.0:
            break
        new_theta = theta - T / Tp
        if new_theta < low or new_theta > high or not np.isfinite(new_theta):
            new_theta = float(np.clip(new_theta, low, high))
        T_abs = abs(T)
        for _ in range(15):
            T_new = score(new_theta)
            if abs(T_new) < T_abs or not np.isfinite(T_new):
                break
            new_theta = 0.5 * (new_theta + theta)
        theta = new_theta

    sL, sH = score(low), score(high)
    if sL * sH <= 0:
        lo, hi = low, high
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            sM = score(mid)
            if abs(sM) < tol:
                return mid
            if sL * sM > 0:
                lo, sL = mid, sM
            else:
                hi = mid
        return 0.5 * (lo + hi)
    return high if (sL > 0 and sH > 0) else low


def _irt_predict(a, b, items, y, theta) -> list[float]:
    """Observed scores on `items`, 2PL prediction at `theta` on all other items."""
    pred = scipy.special.expit(a * (theta - b))
    pred[np.array(items, dtype=int)] = np.array(y, dtype=float)
    return pred.tolist()


def fluid_benchmarking_budgets(
    data: Data,
    budgets: Budgets,
    seed: int = 0,
    **kwargs,
) -> ModelScoresAtBudget:
    """Fluid Benchmarking (Hofmann et al., 2025): 2PL CAT with maximum Fisher information and MAP ability."""
    models = list(data[0]["scores"].keys())
    metric = next(iter(data[0]["scores_metrics"][models[0]]))
    n_models = len(models)
    n_items = len(data)

    S = np.array(
        [[item["scores_metrics"][m][metric] for m in models] for item in data],
        dtype=float,
    ).T  # (n_models, n_items)
    Y = np.array([[item["scores"][m] for m in models] for item in data], dtype=float).T
    costs = np.array([item["cost"] for item in data], dtype=float)

    # Estimate 2PL item parameters (a_j: discrimination, b_j: difficulty)
    item_means = np.clip(np.mean(S, axis=0), 0.05, 0.95)
    # Logit difficulty: lower mean = harder = higher b
    b_params = -scipy.special.logit(item_means)
    # Discrimination: item-rest correlation or std
    item_stds = np.std(S, axis=0)
    a_params = np.clip(item_stds * 4.0, 0.5, 3.0)

    n_per_budget = {b: max(1, min(int(b // (n_models * np.mean(costs))), n_items)) for b in set(budgets)}
    n_max = max([n for n in n_per_budget.values() if n < n_items], default=0)
    cost_div = np.maximum(costs, 1e-12)

    runs = {}
    for m_idx, m in enumerate(models):
        used = np.zeros(n_items, dtype=bool)
        items: list[int] = []
        thetas: list[float] = []
        theta = 0.0
        for _ in range(n_max):
            p = _sigmoid(a_params * (theta - b_params))
            fisher = a_params**2 * (p * (1.0 - p))
            j = int(np.argmax(np.where(~used, fisher / cost_div, -np.inf)))
            used[j] = True
            items.append(j)
            idx = np.flatnonzero(used)  # item order, as the original's NaN mask
            theta = _ability_map(a_params[idx], b_params[idx], Y[m_idx, idx], theta0=theta)
            thetas.append(theta)
        runs[m] = (items, thetas)

    results = []
    for b in budgets:
        n = n_per_budget[b]
        if n >= n_items:
            results.append({m: [item["scores"][m] for item in data] for m in models})
            continue
        out = {}
        for m in models:
            items, thetas = runs[m]
            out[m] = _irt_predict(a_params, b_params, items[:n], [data[j]["scores"][m] for j in items[:n]], thetas[n - 1])
        results.append(out)
    return results
