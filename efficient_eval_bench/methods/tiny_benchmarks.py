import numpy as np

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget, subset_scores


def _binarize(S: np.ndarray) -> np.ndarray:
    """binarize at threshold that preserves the overall mean."""
    return (S >= np.mean(S)).astype(float)


def _kmeans(X: np.ndarray, k: int, seed: int = 0):
    import warnings

    from sklearn.cluster import KMeans
    from sklearn.exceptions import ConvergenceWarning

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        kmeans = KMeans(n_clusters=k, random_state=seed, n_init="auto")
        kmeans.fit(X)
    # anchor = item of the cluster nearest to its centroid, so that the cluster's weight goes to one of its own items
    labels = kmeans.labels_
    anchors = []
    for c in range(k):
        members = np.flatnonzero(labels == c)
        if len(members) == 0:
            anchors.append(int(np.argmin(((X - kmeans.cluster_centers_[c]) ** 2).sum(axis=1))))
            continue
        anchors.append(int(members[np.argmin(((X[members] - kmeans.cluster_centers_[c]) ** 2).sum(axis=1))]))
    return anchors, labels


def _kmeans_anchors(X: np.ndarray, k: int, seed: int = 0) -> list[int]:
    """k-Means clustering; return index of item nearest each centroid."""
    return _kmeans(X, k, seed=seed)[0]


def _fit_irt(Y: np.ndarray, D: int = 10, seed: int = 0) -> np.ndarray:
    """MAP fit of a D-dim 2PL IRT with N(0, 1) priors on Y (n_models, n_items). Returns (n_items, D+1) embeddings [A, b]."""
    from scipy.optimize import minimize

    n_models, n_items = Y.shape
    rng = np.random.default_rng(seed)
    mean_p = np.clip(Y.mean(axis=0), 1e-3, 1 - 1e-3)
    # random start, otherwise theta = 0 is a saddle point and the extra dimensions never move
    A0 = 0.1 * rng.standard_normal((n_items, D))
    A0[:, 0] += 1.0
    b0 = -np.log(mean_p / (1 - mean_p))
    x0 = np.concatenate([A0.ravel(), b0, 0.1 * rng.standard_normal(n_models * D)])

    def nll_grad(x):
        A = x[: n_items * D].reshape(n_items, D)
        b = x[n_items * D : n_items * D + n_items]
        theta = x[n_items * D + n_items :].reshape(n_models, D)
        logits = theta @ A.T - b[None, :]
        nll = (np.logaddexp(0, logits) - Y * logits).sum() + 0.5 * (x**2).sum()
        R = 1 / (1 + np.exp(-logits)) - Y  # (n_models, n_items)
        grad = np.concatenate([(R.T @ theta).ravel(), -R.sum(axis=0), (R @ A).ravel()]) + x
        return nll, grad

    res = minimize(nll_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    A = res.x[: n_items * D].reshape(n_items, D)
    b = res.x[n_items * D : n_items * D + n_items]
    return np.hstack([A, b[:, None]])


def tiny_benchmarks_budgets(data: Data, budgets: Budgets, method: str, seed: int = 0, **kwargs) -> ModelScoresAtBudget:
    """tinyBenchmarks item selection.

    method='clustering': K-Means on binarized response patterns.
    method='irt':        K-Means on 2PL IRT embeddings.
    """
    models = list(data[0]["scores"].keys())
    metric = next(iter(data[0]["scores_metrics"][models[0]]))
    S = np.array([[item["scores_metrics"][m][metric] for m in models] for item in data])  # (n_items, n_models)
    n_items, n_models = S.shape

    Y = _binarize(S)
    if method == "clustering":
        X = Y  # (n_items, n_models)
    elif method == "irt":
        X = _fit_irt(Y.T, seed=seed)  # (n_items, D+1)
    else:
        raise ValueError(f"Unknown method: {method!r}")

    results: ModelScoresAtBudget = []
    for budget in budgets:
        k = max(1, min(budget // n_models, n_items))
        if k >= n_items:
            results.append({m: [item["scores"][m] for item in data] for m in models})
            continue
        anchors, labels = _kmeans(X, k, seed=seed)
        # each anchor stands for its cluster's share of items
        weights = np.bincount(labels, minlength=k) / n_items
        results.append(
            {m: subset_scores(data, m, anchors, estimate=sum(w * data[i]["scores"][m] for i, w in zip(anchors, weights))) for m in models}
        )
    return results
