import numpy as np

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget


def _fit_2pl_irt(Y: np.ndarray) -> tuple:
    """Fit 2PL IRT via MLE on Y (n_models, n_items). Returns a, b, theta."""
    from scipy.optimize import minimize

    n_models, n_items = Y.shape
    eps = 1e-8

    mean_p = np.clip(Y.mean(axis=0), eps, 1 - eps)
    x0 = np.concatenate(
        [
            np.ones(n_items),  # a
            -np.log(mean_p / (1 - mean_p)),  # b
            np.zeros(n_models),  # theta
        ]
    )

    def nll(x):
        a = x[:n_items]
        b = x[n_items : 2 * n_items]
        theta = x[2 * n_items :]
        diff = theta[:, None] - b[None, :]
        raw = a[None, :] * diff
        logits = np.clip(raw, -30, 30)
        p = 1 / (1 + np.exp(-logits))
        pc = np.clip(p, eps, 1 - eps)
        f = -(Y * np.log(pc) + (1 - Y) * np.log(1 - pc)).sum()
        # d nll / d logit, zero where a clip is active
        dz = (p - Y) * ((np.abs(raw) < 30) & (p > eps) & (p < 1 - eps))
        grad = np.concatenate([(dz * diff).sum(0), -(dz * a[None, :]).sum(0), (dz * a[None, :]).sum(1)])
        return f, grad

    res = minimize(nll, x0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    x = res.x
    a = x[:n_items]
    b = x[n_items : 2 * n_items]
    theta = x[2 * n_items :]
    return a, b, theta


def _irt_predict(a: np.ndarray, b: np.ndarray, items: list[int], y: list[float]) -> list[float]:
    """Observed scores on `items`, 2PL prediction at the MAP ability (N(0, 1) prior) on all other items."""
    items_arr, y_arr = np.array(items, dtype=int), np.array(y, dtype=float)
    theta = 0.0
    for _ in range(20):
        p = 1.0 / (1.0 + np.exp(-np.clip(a[items_arr] * (theta - b[items_arr]), -20.0, 20.0)))
        theta += (np.sum(a[items_arr] * (y_arr - p)) - theta) / (np.sum(a[items_arr] ** 2 * p * (1.0 - p)) + 1.0)
    pred = 1.0 / (1.0 + np.exp(-np.clip(a * (theta - b), -20.0, 20.0)))
    pred[items_arr] = y_arr
    return pred.tolist()


def irt_chatbots_budgets(data: Data, budgets: Budgets, seed: int = 0, **kwargs) -> ModelScoresAtBudget:
    """Approximate pairwise comparison with a single binary threshold c = mean(S).
    Fit general 2PL and then prompts selected by their fitted discrimination `a`.
    Each model's score is the 2PL prediction from its ability, estimated on the paid scores of the selected prompts.
    """
    models = list(data[0]["scores"].keys())
    metric = next(iter(data[0]["scores_metrics"][models[0]]))
    S = np.array([[item["scores_metrics"][m][metric] for m in models] for item in data])  # (n_items, n_models)
    n_items, n_models = S.shape

    c = np.mean(S)  # threshold: proxy for the paper's c
    Y = (S >= c).astype(float).T  # (n_models, n_items)
    a, b, _theta = _fit_2pl_irt(Y)
    order = np.argsort(a)[::-1]  # descending discrimination
    a = np.clip(np.nan_to_num(a, nan=1.0), 0.1, 5.0)
    b = np.clip(np.nan_to_num(b, nan=0.0), -5.0, 5.0)

    results: ModelScoresAtBudget = []
    for budget in budgets:
        k = max(1, min(budget // n_models, n_items))
        if k >= n_items:
            results.append({m: [item["scores"][m] for item in data] for m in models})
            continue
        selected = order[:k].tolist()
        # observed scores on the selected prompts, 2PL prediction at the MAP ability elsewhere
        results.append({m: _irt_predict(a, b, selected, [data[i]["scores"][m] for i in selected]) for m in models})
    return results
