import numpy as np
from sklearn.decomposition import TruncatedSVD

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget


def valid_best_model_budgets(
    data: Data,
    budgets: Budgets,
    rank: int = 2,
    batch_frac: float = 0.05,
    tau: int = 10,
    explore_a: float = 1.0,
    seed: int = 0,
    **kwargs,
) -> ModelScoresAtBudget:
    """Prediction-Powered Unbiased Low-Rank Sequential Evaluation (PULSE).

    Algorithm 1 from Tolochinsky, Tenzer & Romano (2026):
    'Valid Best-Model Identification for LLM Evaluation via Low-Rank Factorization'

    Warm-up of one uniform batch per model, then UCB over models (mu_i + range * sqrt(a / |O_i|)).
    The chosen model gets a uniform batch from its unobserved items, and its round estimate is
    (1/n) [sum_O S + lambda sum_U S_hat + sum_batch (S - lambda S_hat) / pi], pi = |batch| / |U|,
    with S_hat from a low-rank completion refitted every tau rounds. mu_i averages the round estimates.
    No training split exists here, so the completion is fitted on the observed paid scores only.
    """
    rng = np.random.default_rng(seed)
    models = list(data[0]["scores"].keys())
    n_models = len(models)
    n_items = len(data)

    scores_mat = np.array([[item["scores"][m] for m in models] for item in data], dtype=float).T
    costs_arr = np.array([item["cost"] for item in data], dtype=float)
    batch = max(1, int(round(batch_frac * n_items)))

    observed = np.zeros((n_models, n_items), dtype=bool)
    cost = 0.0
    for i in range(n_models):
        items = rng.choice(n_items, size=min(batch, n_items), replace=False)
        observed[i, items] = True
        cost += costs_arr[items].sum()

    # warm-up batch is a uniform sample, so its mean is the first unbiased round estimate
    round_est = [[float(scores_mat[i, observed[i]].mean())] for i in range(n_models)]
    residuals = [[] for _ in range(n_models)]
    lo, hi = float(scores_mat[observed].min()), float(scores_mat[observed].max())
    spread = max(hi - lo, 1e-8)

    def _complete() -> np.ndarray:
        M = np.where(observed, scores_mat, np.nan)
        M = np.where(observed, M, np.nanmean(M, axis=1, keepdims=True))
        r = min(rank, n_models - 1, n_items - 1)
        if r >= 1:
            svd = TruncatedSVD(n_components=r, random_state=seed)
            M = svd.inverse_transform(svd.fit_transform(M))
        return np.clip(M, lo, hi)

    S_hat = _complete()
    step = 0
    results_map = {}
    for budget in sorted(set(budgets)):
        while cost < budget:
            n_obs = observed.sum(axis=1)
            open_models = np.where(n_obs < n_items)[0]
            if len(open_models) == 0:
                break
            mu = np.array([np.mean(r) for r in round_est])
            ucb = mu + spread * np.sqrt(explore_a / np.maximum(n_obs, 1))
            i = open_models[np.argmax(ucb[open_models])]

            unobs = np.where(~observed[i])[0]
            b = int(min(batch, len(unobs), max(1, budget - cost)))
            picked = rng.choice(unobs, size=b, replace=False)
            pi = b / len(unobs)

            s_hat_u = S_hat[i, unobs]
            if residuals[i] and np.sum(s_hat_u**2) > 0:
                lam = 1.0 - np.sum(s_hat_u) * np.mean(residuals[i]) / (len(unobs) * np.sum(s_hat_u**2))
                lam = float(np.clip(lam, 0.0, 1.0))
            else:
                lam = 1.0
            z = np.sum(scores_mat[i, picked] - lam * S_hat[i, picked]) / pi
            theta = (scores_mat[i, observed[i]].sum() + lam * s_hat_u.sum() + z) / n_items
            round_est[i].append(float(theta))
            residuals[i].extend((scores_mat[i, picked] - S_hat[i, picked]).tolist())

            observed[i, picked] = True
            cost += costs_arr[picked].sum()
            step += 1
            if step % tau == 0:
                S_hat = _complete()

        # per-item vector: observed scores and completion, shifted so its mean is mu_i
        pred = np.where(observed, scores_mat, _complete())
        mu = np.array([np.mean(r) for r in round_est])
        pred = pred + (mu - pred.mean(axis=1))[:, None]
        results_map[budget] = {m: pred[i].tolist() for i, m in enumerate(models)}

    return [results_map[b] for b in budgets]
