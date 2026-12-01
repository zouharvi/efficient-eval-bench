import copy

import subset2evaluate.select_subset

from efficient_eval_bench.methods import (
    Budget,
    Budgets,
    Data,
    ModelScoresAtBudget,
    ModelScoresSubset,
    subset_scores,
)


def subset2evaluate_to_ours_budgets(data: Data, budgets: Budgets, method: str, **kwargs) -> ModelScoresAtBudget:
    data_orig = data
    data = copy.deepcopy(data)
    for i, item in enumerate(data):
        item["idx"] = i  # type: ignore
        item["scores_true"] = item["scores"]  # type: ignore
        item["scores"] = item["scores_metrics"]  # type: ignore
    data_sorted: Data = subset2evaluate.select_subset.basic(data=data, method=method, **kwargs)  # type: ignore
    model_scores: ModelScoresAtBudget = []
    models = data_sorted[0]["scores"].keys()
    # we're modifying the data, so let's copy it

    for budget in budgets:
        # the budget is inflated by the number of models
        budget = int(budget / len(models))
        items = [item["idx"] for item in data_sorted[:budget]]  # type: ignore
        model_scores.append({model: subset_scores(data_orig, model, items) for model in models})
    return model_scores


def subset2evaluate_to_ours(data: Data, budget: Budget, method: str, **kwargs) -> ModelScoresSubset:
    return subset2evaluate_to_ours_budgets(data=data, budgets=[budget], method=method, **kwargs)[0]
