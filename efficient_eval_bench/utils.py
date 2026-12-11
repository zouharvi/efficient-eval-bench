import numpy as np
import scipy.stats

from efficient_eval_bench.methods import ModelScores, ModelScoresSubset, model_estimate


def meta_evaluate_scores_subset(model_scores: ModelScoresSubset, model_scores_all: ModelScores) -> dict[str, float]:
    """Meta-evaluate subset evaluation scores against ground-truth full-benchmark scores.

    Computes:
      - corr_tau: Kendall tau correlation of model scores.
      - corr_wtau: Weighted Kendall tau focusing on top-ranked models.
      - model_mae: Average absolute error in estimating each model's benchmark score:
          mean_{m in M} |estimate_m - mean(all_m)|
      - item_mae: Average absolute error across individual item predictions:
          mean_{m in M} mean_{x in X} |pred(m, x) - true(m, x)|
    """
    models = list(model_scores.keys())
    n_items = len(model_scores_all[models[0]])

    # model estimate and, for SubsetScores, the item indices with their observed scores
    model_avg, observed = [], {}
    for m in models:
        out = model_scores[m]
        if isinstance(out, dict):
            observed[m] = (np.array(out["items"], dtype=int), np.array(out["scores"], dtype=float))
        elif len(out) != n_items:
            raise ValueError(f"{m}: got {len(out)} scores for {n_items} items; return SubsetScores for a subset")
        model_avg.append(model_estimate(out))
    model_avg_true = [float(np.mean(model_scores_all[model])) for model in models]
    mae_model = float(np.mean(np.abs(np.array(model_avg) - np.array(model_avg_true))))

    # item_mae: observed scores on evaluated items; elsewhere the model estimate plus the item's
    # mean residual (score - model estimate) over the models that evaluated it
    resid_sum, resid_count = np.zeros(n_items), np.zeros(n_items)
    for m_i, m in enumerate(models):
        if m in observed:
            items, scores = observed[m]
            np.add.at(resid_sum, items, scores - model_avg[m_i])
            np.add.at(resid_count, items, 1)
    item_effects = np.divide(resid_sum, resid_count, out=np.zeros(n_items), where=resid_count > 0)

    item_errors = []
    for m_i, m in enumerate(models):
        if m in observed:
            pred = model_avg[m_i] + item_effects
            items, scores = observed[m]
            pred[items] = scores
        else:
            pred = np.array(model_scores[m], dtype=float)
        item_errors.append(np.mean(np.abs(pred - np.array(model_scores_all[m]))))
    mae_item = float(np.mean(item_errors))

    return {
        "corr_tau": scipy.stats.kendalltau(model_avg, model_avg_true).correlation,  # type: ignore
        "corr_wtau": scipy.stats.weightedtau(model_avg, model_avg_true, weigher=lambda rank: 1 / (rank + 1)**2).correlation,  # type: ignore
        "mae_model": mae_model,
        "mae_item": mae_item,
    }
