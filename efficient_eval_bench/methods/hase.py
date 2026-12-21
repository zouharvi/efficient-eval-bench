import numpy as np
from sklearn.linear_model import Ridge

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget, subset_scores


def hase_budgets(
    data: Data,
    budgets: Budgets,
    max_sources: int = 50,
    source_frac: float = 0.2,
    n_probes: int = 20,
    lam: float = 0.75,
    alpha: float = 10.0,
    seed: int = 0,
    **kwargs,
) -> ModelScoresAtBudget:
    """History-Assisted Score Estimation (HASE).

    Algorithm 1 from Xu & Xu (AIAC 2026):
    'HASE: History-Assisted Score Estimation for Efficient LLM Evaluation'

    Greedily selects a target-specific cohort of historical source models balancing
    probe agreement on q initial probes with pairwise source complementarity, fits
    Ridge regression on all observed items, and reconstructs full-benchmark scores
    via AIPW estimation.
    """
    rng = np.random.default_rng(seed)
    models = list(data[0]["scores"].keys())
    metric = next(iter(data[0]["scores_metrics"][models[0]]))
    n_models = len(models)
    n_items = len(data)

    S_metric = np.array([[item["scores_metrics"][m][metric] for m in models] for item in data], dtype=float)
    S_true = np.array([[item["scores"][m] for item in data] for m in models], dtype=float)

    # Pairwise source redundancy R(s, c) = |corr(x_s, x_c)| across all M items (Eq. 3)
    X_centered = S_metric - S_metric.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(X_centered, axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        X_unit = np.divide(X_centered, norms, out=np.zeros_like(X_centered), where=norms > 1e-12)
    R_all = np.clip(np.abs(X_unit.T @ X_unit), 0.0, 1.0)
    np.fill_diagonal(R_all, 1.0)

    results: ModelScoresAtBudget = []
    for budget in budgets:
        b = max(2, min(budget // n_models, n_items))
        if b >= n_items:
            results.append({m: [float(item["scores"][m]) for item in data] for m in models})
            continue

        perm = rng.permutation(n_items)
        obs_idx = perm[:b]
        unobs_idx = perm[b:]
        q = min(n_probes, b)
        probe_idx = obs_idx[:q]

        model_scores = {}
        for t_idx, m in enumerate(models):
            if n_models > 1:
                src_pool = np.array([s for s in range(n_models) if s != t_idx], dtype=int)
            else:
                src_pool = np.array([0], dtype=int)
            n_src = len(src_pool)
            k_sel = min(max_sources, n_src, max(1, round(source_frac * n_src)))

            # Probe agreement r_t(s) on P_t (Eq. 2)
            y_probe = S_true[t_idx, probe_idx]
            S_probe = S_metric[np.ix_(probe_idx, src_pool)]
            r_t = 1.0 - np.mean(np.clip(np.abs(y_probe[:, None] - S_probe), 0.0, 1.0), axis=0)

            # Greedy similarity-complementarity source selection (Eqs. 4-6)
            if k_sel >= n_src:
                chosen_local = list(range(n_src))
            else:
                R_sub = R_all[np.ix_(src_pool, src_pool)]
                if n_src > 1:
                    D0 = 1.0 - (R_sub.sum(axis=1) - np.diag(R_sub)) / (n_src - 1)
                else:
                    D0 = np.ones(1, dtype=float)

                first = int(np.argmax(lam * r_t + (1.0 - lam) * D0))
                chosen_local = [first]
                selected_mask = np.zeros(n_src, dtype=bool)
                selected_mask[first] = True
                red_sum = R_sub[:, first].copy()

                for step in range(1, k_sel):
                    div = 1.0 - (red_sum / step)
                    g = lam * r_t + (1.0 - lam) * div
                    g[selected_mask] = -np.inf
                    nxt = int(np.argmax(g))
                    chosen_local.append(nxt)
                    selected_mask[nxt] = True
                    red_sum += R_sub[:, nxt]

            C_t = src_pool[chosen_local]

            # Ridge regression on all b observed items (Eq. 7) + AIPW reconstruction (Eq. 8)
            X_obs = S_metric[np.ix_(obs_idx, C_t)]
            X_unobs = S_metric[np.ix_(unobs_idx, C_t)]
            y_obs = S_true[t_idx, obs_idx]

            rgs = Ridge(alpha=alpha)
            rgs.fit(X_obs, y_obs)
            m_obs = float(np.mean(rgs.predict(X_obs)))
            m_unobs = float(np.mean(rgs.predict(X_unobs)))

            mu_hat = float(np.mean(y_obs) + ((n_items - b) / n_items) * (m_unobs - m_obs))
            model_scores[m] = subset_scores(data, m, obs_idx, estimate=mu_hat)

        results.append(model_scores)

    return results
