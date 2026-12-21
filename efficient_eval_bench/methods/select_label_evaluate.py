import numpy as np

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget, subset_scores


def select_label_evaluate_budgets(
    data: Data,
    budgets: Budgets,
    uniform_mix: float = 0.1,
    seed: int = 0,
    **kwargs,
) -> ModelScoresAtBudget:
    """Select, Label, Evaluate: Active Testing in NLP.

    Algorithm from Purificato et al. (Amazon / Sapienza, 2026):
    'Select, Label, Evaluate: Active Testing in NLP'

    Uncertainty sampling: item i is included with probability pi_i = k * u_i / U (u_i = cross-model
    metric std, mixed with uniform so every item has pi_i > 0), drawn without replacement, and the
    score is the Horvitz-Thompson estimate (1/N) sum_i s_i / pi_i.
    """
    models = list(data[0]["scores"].keys())
    metric = next(iter(data[0]["scores_metrics"][models[0]]))
    n_models = len(models)
    n_items = len(data)

    S_metric = np.array([[item["scores_metrics"][m][metric] for m in models] for item in data], dtype=float)
    u = np.std(S_metric, axis=1)
    q = np.full(n_items, 1.0 / n_items) if u.sum() <= 0 else (1.0 - uniform_mix) * u / u.sum() + uniform_mix / n_items

    rng = np.random.default_rng(seed)
    results: ModelScoresAtBudget = []
    for budget in budgets:
        k = max(1, min(budget // n_models, n_items))

        if k >= n_items:
            results.append({m: [float(item["scores"][m]) for item in data] for m in models})
            continue

        pi = _inclusion_probs(q, k)
        sample = _systematic_pps(pi, rng)
        w = 1.0 / (n_items * pi[sample])
        results.append({m: subset_scores(data, m, sample, estimate=sum(data[i]["scores"][m] * wi for i, wi in zip(sample, w))) for m in models})

    return results


def _inclusion_probs(q: np.ndarray, k: int) -> np.ndarray:
    """pi_i proportional to q_i with sum k, items that would exceed 1 are taken with certainty."""
    pi = np.zeros_like(q)
    certain = np.zeros(len(q), dtype=bool)
    while True:
        rest = ~certain
        pi[rest] = (k - certain.sum()) * q[rest] / q[rest].sum()
        pi[certain] = 1.0
        new = rest & (pi >= 1.0)
        if not new.any():
            return pi
        certain |= new


def _systematic_pps(pi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Systematic sampling on a random order: draws round(sum pi) items with exact inclusion probabilities pi."""
    order = rng.permutation(len(pi))
    cum = np.concatenate([[0.0], np.cumsum(pi[order])])
    points = rng.random() + np.arange(int(round(cum[-1])))
    idx = np.searchsorted(cum, points, side="right") - 1
    return order[np.clip(idx, 0, len(pi) - 1)]
