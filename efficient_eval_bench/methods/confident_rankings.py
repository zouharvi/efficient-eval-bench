import numpy as np
from scipy.special import expit, logit, ndtr

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget


def confident_rankings_budgets(
    data: Data,
    budgets: Budgets,
    confidence: float = 0.95,
    n_init: int = 10,
    eps: float = 1e-3,
    seed: int = 0,
    **kwargs,
) -> ModelScoresAtBudget:
    """Continuous Computerized Adaptive Testing with Confident Multi-Model Ranking.

    Algorithm from Balkir et al. (2026):
    'Confident Rankings with Fewer Items: Adaptive LLM Evaluation with Continuous Scores'

    Response model y ~ N(mu, k mu (1 - mu)), mu = sigmoid(theta - b). Item difficulties b and the
    noise k are calibrated on the metric (min-max normalised), items negatively correlated with
    ability are dropped from the adaptive pool. Abilities have a N(median(b), 25) prior and a grid
    posterior; theta is the posterior mean and SE = 1 / sqrt(sum_i I_i), I_i = mu (1 - mu) / k.
    1. Warm-up: n_init maximum-information items per model.
    2. While an adjacent pair is unresolved at level `confidence`, test the model in such a pair
       with the largest SE^2 / (n + 1) on its maximum-information item.
    Unadministered items are predicted by mu(theta, b), mapped back to the paid-score scale.
    """
    models = list(data[0]["scores"].keys())
    metric = next(iter(data[0]["scores_metrics"][models[0]]))
    n_models = len(models)
    n_items = len(data)

    def _norm(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        return np.clip((x - lo) / max(hi - lo, 1e-12), eps, 1.0 - eps)

    S = np.array([[item["scores_metrics"][m][metric] for m in models] for item in data], dtype=float)
    Y_cal = _norm(S, S.min(), S.max())
    b = -logit(np.clip(Y_cal.mean(axis=1), eps, 1.0 - eps))
    theta_cal = logit(np.clip(Y_cal.mean(axis=0), eps, 1.0 - eps))
    mu_cal = expit(theta_cal[None, :] - b[:, None])
    k_noise = max(float(np.sum((Y_cal - mu_cal) ** 2) / np.sum(mu_cal * (1.0 - mu_cal))), 1e-6)

    ability = Y_cal.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.array([np.corrcoef(Y_cal[j], ability)[0, 1] for j in range(n_items)])
    pool = ~(np.nan_to_num(corr, nan=0.0) < 0)
    if not pool.any():
        pool[:] = True

    scores_mat = np.array([[item["scores"][m] for m in models] for item in data], dtype=float)
    costs_arr = np.array([item["cost"] for item in data], dtype=float)

    grid = np.linspace(np.median(b) - 15.0, np.median(b) + 15.0, 601)
    log_prior = -0.5 * (grid - np.median(b)) ** 2 / 25.0
    log_post = np.tile(log_prior, (n_models, 1))
    used_mask = np.zeros((n_models, n_items), dtype=bool)
    counts = np.zeros(n_models, dtype=int)
    thetas = np.full(n_models, float(np.median(b)))
    se = np.full(n_models, 5.0)
    cost = 0.0
    paid_lo = paid_hi = None

    def _info(theta: float, items: np.ndarray) -> np.ndarray:
        mu = expit(theta - b[items])
        return mu * (1.0 - mu) / k_noise

    def _administer(m_idx: int, j: int) -> None:
        nonlocal cost
        used_mask[m_idx, j] = True
        counts[m_idx] += 1
        cost += costs_arr[j]

    def _update(m_idx: int, items: np.ndarray) -> None:
        y = _norm(scores_mat[items, m_idx], paid_lo, paid_hi)
        mu = np.clip(expit(grid[:, None] - b[items][None, :]), eps, 1.0 - eps)
        var = k_noise * mu * (1.0 - mu)
        log_post[m_idx] += np.sum(-0.5 * np.log(var) - 0.5 * (y[None, :] - mu) ** 2 / var, axis=1)
        w = np.exp(log_post[m_idx] - log_post[m_idx].max())
        thetas[m_idx] = float(np.sum(w * grid) / w.sum())
        se[m_idx] = 1.0 / np.sqrt(max(np.sum(_info(thetas[m_idx], np.where(used_mask[m_idx])[0])), 1e-12))

    def _next_item(m_idx: int) -> int | None:
        avail = np.where(pool & ~used_mask[m_idx])[0]
        if len(avail) == 0:
            avail = np.where(~used_mask[m_idx])[0]
        if len(avail) == 0:
            return None
        return int(avail[np.argmax(_info(thetas[m_idx], avail))])

    # warm-up: same maximum-information items at the prior mean for every model
    avail = np.where(pool)[0]
    warmup = avail[np.argsort(-_info(thetas[0], avail))[: min(max(2, n_init), len(avail))]]
    for m_idx in range(n_models):
        for j in warmup:
            _administer(m_idx, j)
    # paid scores are mapped to [eps, 1 - eps] with the range seen in warm-up
    paid_lo, paid_hi = float(scores_mat[warmup].min()), float(scores_mat[warmup].max())
    for m_idx in range(n_models):
        _update(m_idx, warmup)

    results_map = {}
    for budget in sorted(set(budgets)):
        while cost < budget:
            order = np.argsort(-thetas)
            diffs = thetas[order[:-1]] - thetas[order[1:]]
            denoms = np.sqrt(se[order[:-1]] ** 2 + se[order[1:]] ** 2)
            probs = ndtr(diffs / np.maximum(1e-8, denoms))
            uncertain = (probs > 1.0 - confidence) & (probs < confidence)
            if not np.any(uncertain):
                break

            unc_pairs = np.where(uncertain)[0]
            candidates = np.unique(np.concatenate([order[unc_pairs], order[unc_pairs + 1]]))
            candidates = candidates[counts[candidates] < n_items]
            if len(candidates) == 0:
                break

            marginal_var = (se[candidates] ** 2) / (counts[candidates] + 1.0)
            best_cands = candidates[np.argsort(-marginal_var)]
            batch_limit = min(max(10, min(100, n_models // 2)), int(budget - cost) + 1)
            added = 0
            for m_idx in best_cands[:batch_limit]:
                if cost >= budget:
                    break
                j = _next_item(m_idx)
                if j is None:
                    continue
                _administer(m_idx, j)
                _update(m_idx, np.array([j]))
                added += 1
            if added == 0:
                break

        snapshot = {}
        for m_idx, m in enumerate(models):
            pred = paid_lo + (paid_hi - paid_lo) * expit(thetas[m_idx] - b)
            pred[used_mask[m_idx]] = scores_mat[used_mask[m_idx], m_idx]
            snapshot[m] = pred.tolist()
        results_map[budget] = snapshot

    return [results_map[b] for b in budgets]
