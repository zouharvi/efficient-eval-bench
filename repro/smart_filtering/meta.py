import ast
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
MAIN_PY = HERE / "orig" / "SMART-Filtering" / "filtering" / "main.py"


def arena_elo():
    # the Elo dict is a literal inside main() (main.py:174-189); read it from the source instead of copying it
    for node in ast.walk(ast.parse(MAIN_PY.read_text())):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "lm_arena_elo_scores":
            return ast.literal_eval(node.value)
    raise RuntimeError("lm_arena_elo_scores not found in main.py")


def rank_metrics(acc_org, acc_sub, models, elo):
    # main.py:157-205 on per-model accuracies rounded to 3 decimals as in main.py:151-152
    model_ranking_org = [models[i] for i in np.argsort(list(acc_org.values()))[::-1][: len(models)]]
    model_ranking_sub = [models[i] for i in np.argsort(list(acc_sub.values()))[::-1][: len(models)]]
    ranking_org = list(range(len(model_ranking_org)))
    ranking_sub = [model_ranking_sub.index(m) for m in model_ranking_org]
    tau = stats.kendalltau(ranking_org, ranking_sub).statistic
    in_elo = [m for m in model_ranking_org if m in elo]
    arena = [elo[m] for m in in_elo]
    return {
        "kendall_tau": float(tau),
        "pearson_org": float(stats.pearsonr(arena, [acc_org[m] for m in in_elo])[0]),
        "pearson_sub": float(stats.pearsonr(arena, [acc_sub[m] for m in in_elo])[0]),
        "n_models": len(models),
        "n_models_elo": len(in_elo),
    }


def metrics_from_matrix(correct, models, idx, elo):
    idx = np.asarray(sorted(set(int(i) for i in idx)), dtype=int)
    acc_org = {m: round(float(correct[k].mean()), 3) for k, m in enumerate(models)}
    acc_sub = {m: round(float(correct[k, idx].mean()), 3) for k, m in enumerate(models)}
    return rank_metrics(acc_org, acc_sub, models, elo) | {"n_items": int(len(idx))}
