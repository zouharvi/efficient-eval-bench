import numpy as np
import scipy.stats

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget, subset_scores


def _outcomes(X: np.ndarray, ref: np.ndarray, draw_tol: float) -> np.ndarray:
    # win / draw / loss of each model against the reference on each item, as +1 / 0 / -1
    d = X - ref[None, :]
    return np.where(np.abs(d) <= draw_tol, 0.0, np.sign(d))


def llm_selector_budgets(
    data: Data,
    budgets: Budgets,
    eps_loss: float = 0.2,
    eps_draw: float = 0.4,
    baseline: str | None = None,
    draw_tol: float = 0.0,
    seed: int = 0,
    **kwargs,
) -> ModelScoresAtBudget:
    """LLM Selector (arXiv:2510.09418v1): label the query whose weak-judge outcomes minimise the
    expected entropy of the posterior over the best model, then update the posterior with the oracle
    outcome. Outcomes are wins/draws/losses against `baseline` (per-item median score if None);
    under "h is best", h loses with prob eps_loss and draws with prob eps_draw."""
    models = list(data[0]["scores"].keys())
    metrics = list(data[0]["scores_metrics"][models[0]].keys())
    n_models = len(models)
    n_items = len(data)
    costs = np.array([item["cost"] for item in data], dtype=float)

    W = np.array([[[item["scores_metrics"][m][k] for item in data] for m in models] for k in metrics], dtype=float)
    if baseline is None:
        W_ref = np.median(W, axis=1)
    else:
        W_ref = W[:, models.index(baseline)]
    lik = [
        eps_loss ** (g < 0) * eps_draw ** (g == 0) * (1 - eps_loss - eps_draw) ** (g > 0)
        for g in (_outcomes(W[k], W_ref[k], draw_tol) for k in range(len(metrics)))
    ]
    metric_w = np.ones(len(metrics)) / len(metrics)

    posterior = np.ones(n_models) / n_models
    selected: list[int] = []
    unlabeled = list(range(n_items))
    spent = 0.0
    results_map = {}

    for b in sorted(set(budgets)):
        while unlabeled:
            cand = np.array(unlabeled)
            h_est = 0.0
            for k in range(len(metrics)):
                post_est = posterior[:, None] * lik[k][:, cand]
                post_est /= post_est.sum(axis=0)
                h_est += metric_w[k] * scipy.stats.entropy(post_est, axis=0)
            if np.all(costs[cand] == costs[cand[0]]):
                j = int(cand[np.argmin(h_est)])
            else:
                j = int(cand[np.argmax((scipy.stats.entropy(posterior) - h_est) / costs[cand])])
            if spent + costs[j] * n_models > b + 1e-9:
                break
            unlabeled.remove(j)
            selected.append(j)
            spent += costs[j] * n_models

            y = np.array([data[j]["scores"][m] for m in models], dtype=float)
            y_ref = np.median(y) if baseline is None else y[models.index(baseline)]
            g = _outcomes(y[:, None], np.array([y_ref]), draw_tol)[:, 0]
            posterior = posterior * eps_loss ** (g < 0) * eps_draw ** (g == 0) * (1 - eps_loss - eps_draw) ** (g > 0)
            posterior /= posterior.sum()

        results_map[b] = {m: subset_scores(data, m, selected or [0]) for m in models}

    return [results_map[b] for b in budgets]


def select_llm_budgets(
    data: Data,
    budgets: Budgets,
    temperature: float = 0.05,
    seed: int = 0,
    **kwargs,
) -> ModelScoresAtBudget:
    """SELECT-LLM: Large Language Model Selection with Limited Annotations.

    Paper: "Large Language Model Selection with Limited Annotations" (arXiv:2605.24981)

    Actively selects queries that maximize the expected information gain across
    candidate models, weighted by posterior model belief and pairwise discrepancies.
    """
    models = list(data[0]["scores"].keys())
    metric = next(iter(data[0]["scores_metrics"][models[0]]))
    n_models = len(models)
    n_items = len(data)

    S = np.array(
        [[item["scores_metrics"][m][metric] for m in models] for item in data],
        dtype=float,
    ).T  # (n_models, n_items)
    costs = np.array([item["cost"] for item in data], dtype=float)

    selected_items: list[int] = []
    available = set(range(n_items))

    first_item = int(np.argmax(np.var(S, axis=0) / (costs + 1e-6)))
    selected_items.append(first_item)
    available.remove(first_item)

    current_cost = float(costs[first_item] * n_models)
    results_map = {}
    sorted_budgets = sorted(set(budgets))

    for b in sorted_budgets:
        while current_cost < b and available:
            S_obs = S[:, selected_items]
            mu = np.mean(S_obs, axis=1)

            scaled_mu = (mu - np.max(mu)) / max(1e-4, temperature)
            exp_mu = np.exp(np.clip(scaled_mu, -50, 0))
            p = exp_mu / np.sum(exp_mu)

            # Pairwise discrepancy weighted by p_i * p_j
            cand_list = list(available)
            S_cand = S[:, cand_list]  # (n_models, n_cand)

            # Vectorized pairwise absolute difference:
            # D_cand[c] = sum_{i < j} p[i] p[j] |S[i, c] - S[j, c]|
            diffs = np.abs(S_cand[:, None, :] - S_cand[None, :, :])  # (m, m, c)
            weights = p[:, None, None] * p[None, :, None]  # (m, m, 1)
            disc = np.sum(weights * diffs, axis=(0, 1))

            scores = disc / (costs[cand_list] + 1e-6)
            best_cand_idx = int(np.argmax(scores))
            picked_item = cand_list[best_cand_idx]

            selected_items.append(picked_item)
            available.remove(picked_item)
            current_cost += float(costs[picked_item] * n_models)

        results_map[b] = {m: subset_scores(data, m, selected_items) for m in models}

    return [results_map[b] for b in budgets]
