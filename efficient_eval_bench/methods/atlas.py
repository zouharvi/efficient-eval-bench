import numpy as np
import scipy.special

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget

EAP_X = np.linspace(-4.0, 4.0, 33)
EAP_LOG_PRIOR = -0.5 * EAP_X**2
RANDOMESQUE = 5


def _p3(theta, a, b, g):
    return g + (1.0 - g) * scipy.special.expit(np.multiply.outer(theta, a) - a * b)


def _fit_3pl_irt(Y: np.ndarray, n_quad: int = 61, max_cycles: int = 500, tol: float = 1e-4) -> tuple:
    """Marginal-ML 3PL fit by EM on Y (n_models, n_items), NaN = missing, like mirt(itemtype="3PL", method="EM").
    Returns a, b, g with P = g + (1 - g) * expit(a * (theta - b))."""
    from scipy.optimize import minimize

    n_models, n_items = Y.shape
    obs = ~np.isnan(Y)
    Y1 = np.where(obs, Y, 0.0)
    Y0 = np.where(obs, 1.0 - Y, 0.0)
    xq = np.linspace(-6.0, 6.0, n_quad)
    log_w = -0.5 * xq**2
    log_w -= scipy.special.logsumexp(log_w)

    mean_p = np.clip(np.nanmean(Y, axis=0), 0.01, 0.99)
    x = np.concatenate([np.ones(n_items), scipy.special.logit(mean_p), np.full(n_items, scipy.special.logit(0.2))])
    bounds = [(-50.0, 50.0)] * (2 * n_items) + [(-15.0, 15.0)] * n_items

    def probs(x):
        a, d, g = x[:n_items], x[n_items : 2 * n_items], scipy.special.expit(x[2 * n_items :])
        s = scipy.special.expit(np.outer(a, xq) + d[:, None])  # (items, quad)
        P = np.clip(g[:, None] + (1.0 - g[:, None]) * s, 1e-10, 1 - 1e-10)
        return a, g, s, P

    for _ in range(max_cycles):
        _, _, _, P = probs(x)
        LL = Y1 @ np.log(P) + Y0 @ np.log1p(-P) + log_w  # (models, quad)
        post = np.exp(LL - scipy.special.logsumexp(LL, axis=1, keepdims=True))
        r1 = Y1.T @ post
        r0 = Y0.T @ post

        def nll(x):
            a, g, s, P = probs(x)
            dl = r1 / P - r0 / (1.0 - P)
            dz = dl * (1.0 - g[:, None]) * s * (1.0 - s)
            grad = np.concatenate([(dz * xq).sum(1), dz.sum(1), (dl * (1.0 - s)).sum(1) * g * (1.0 - g)])
            return -float(np.sum(r1 * np.log(P) + r0 * np.log1p(-P))), -grad

        x_new = minimize(nll, x, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 50}).x
        done = np.max(np.abs(x_new - x)) < tol
        x = x_new
        if done:
            break

    a, d, g = x[:n_items], x[n_items : 2 * n_items], scipy.special.expit(x[2 * n_items :])
    a = np.where(np.abs(a) < 1e-8, 1e-8, a)
    return a, -d / a, g


def _eap(items, y, a, b, g) -> float:
    """catR eapEst defaults: N(0, 1) prior, 33 points on [-4, 4], trapezoidal rule."""
    P = np.clip(_p3(EAP_X, a[items], b[items], g[items]), 1e-10, 1 - 1e-10)
    logw = EAP_LOG_PRIOR + (np.log(P) * y + np.log1p(-P) * (1.0 - y)).sum(axis=1)
    w = np.exp(logw - logw.max())
    return float(np.trapezoid(EAP_X * w, EAP_X) / np.trapezoid(w, EAP_X))


def _info3(theta, a, b, g):
    s = scipy.special.expit(a * (theta - b))
    P = np.clip(g + (1.0 - g) * s, 1e-10, 1 - 1e-10)
    return (a * (1.0 - g) * s * (1.0 - s)) ** 2 / (P * (1.0 - P))


def _pirt_predict(a, b, g, items, y, theta) -> list[float]:
    """04_pirt_accuracy.r: observed scores on `items`, 3PL probability (g if a <= 0) elsewhere."""
    pred = np.where(a > 0, _p3(theta, a, b, g), g)
    pred[np.asarray(items, dtype=int)] = y
    return pred.tolist()


def _run_cat(resp, a, b, g, n, rng):
    """03_atlas_cat.r: random first item with |b| < 0.5, then MFI with randomesque 5, EAP after each item."""
    cand = np.flatnonzero(np.abs(b) < 0.5)
    first = int(np.argmin(np.abs(b))) if len(cand) == 0 else int(cand[0]) if len(cand) == 1 else int(rng.choice(cand))
    items, thetas = [first], []
    avail = np.ones(len(a), dtype=bool)
    avail[first] = False
    while True:
        thetas.append(_eap(np.array(items), resp[items], a, b, g))
        if len(items) == n:
            return items, thetas
        free = np.flatnonzero(avail)
        top = free[np.argsort(-_info3(thetas[-1], a[free], b[free], g[free]), kind="stable")[:RANDOMESQUE]]
        nxt = int(rng.choice(top))
        items.append(nxt)
        avail[nxt] = False


def atlas_budgets(data: Data, budgets: Budgets, seed: int = 0, **kwargs) -> ModelScoresAtBudget:
    """ATLAS (Li et al., 2025): 3PL IRT on the binarized proxy metric, adaptive testing per model with
    randomesque MFI and EAP ability, p-IRT accuracy (observed + predicted) as the score."""
    models = list(data[0]["scores"].keys())
    metric = next(iter(data[0]["scores_metrics"][models[0]]))
    n_models = len(models)
    n_items = len(data)

    S = np.array([[item["scores_metrics"][m][metric] for m in models] for item in data], dtype=float)
    Y = (S >= float(np.mean(S))).astype(float).T  # (n_models, n_items)
    a, b, g = _fit_3pl_irt(Y)
    a, b, g = (np.nan_to_num(np.asarray(v, dtype=float)) for v in (a, b, g))

    ks = [max(1, min(budget // n_models, n_items)) for budget in budgets]
    k_max = max([k for k in ks if k < n_items], default=0)
    runs = {}
    if k_max:
        for i, m in enumerate(models):
            resp = np.array([item["scores"][m] for item in data], dtype=float)
            runs[m] = (resp, *_run_cat(resp, a, b, g, k_max, np.random.default_rng([seed, i])))

    results: ModelScoresAtBudget = []
    for k in ks:
        if k >= n_items:
            results.append({m: [float(item["scores"][m]) for item in data] for m in models})
            continue
        results.append({m: _pirt_predict(a, b, g, items[:k], resp[items[:k]], thetas[k - 1]) for m, (resp, items, thetas) in runs.items()})
    return results
