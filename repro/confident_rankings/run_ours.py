# our method on the same hold-out sets, at the original's per-run item count as budget
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json

SMOKE = os.environ.get("SMOKE") == "1"
try:
    from efficient_eval_bench.methods import model_estimate
    from efficient_eval_bench.methods.confident_rankings import confident_rankings_budgets
except ImportError:
    # smoke only: the package __init__ imports every method's dependencies; load just this file
    if not SMOKE:
        raise
    import importlib.util
    import types
    import efficient_eval_bench
    stub = types.ModuleType("efficient_eval_bench.methods")
    stub.Budgets = stub.Data = stub.ModelScoresAtBudget = list
    stub.model_estimate = lambda out: float(np.mean(out["scores"])) if isinstance(out, dict) else float(np.mean(out))
    sys.modules["efficient_eval_bench.methods"] = stub
    path = HERE.parent.parent / "efficient_eval_bench" / "methods" / "confident_rankings.py"
    spec = importlib.util.spec_from_file_location("efficient_eval_bench.methods.confident_rankings", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model_estimate, confident_rankings_budgets = stub.model_estimate, mod.confident_rankings_budgets
    print("SMOKE: loaded confident_rankings.py without the package __init__", flush=True)

EVAL_TEMP = "temp_0.0"
OTHER_TEMPS = ["temp_0.4", "temp_0.7", "temp_1.0"]

orig = json.loads((WORK / "orig.json").read_text())
scores_json = json.loads((HERE / "orig" / "data" / "scores.json").read_text())


def kendall(pred, gt):
    # experiments/metrics/evaluation.py:17-49
    g = {m: i for i, m in enumerate(gt)}
    p = {m: i for i, m in enumerate(pred)}
    common = list(set(g) & set(p))
    tau, _ = stats.kendalltau([g[m] for m in common], [p[m] for m in common])
    return 0.0 if np.isnan(tau) else float(tau)


def to_data(ds, models, metric):
    raw = scores_json["datasets"][ds]["scores"]
    ids = sorted(int(i) for i in scores_json["datasets"][ds]["items"])
    # items without a temp_0.0 score for every model are dropped (orig scores them 0.5 in the ranker)
    ids = [i for i in ids if all(str(i) in raw[m][EVAL_TEMP] for m in models)]
    data = []
    for i in ids:
        sc = {m: float(raw[m][EVAL_TEMP][str(i)]) for m in models}
        if metric == "self":
            mt = sc
        else:
            mt = {m: float(np.mean([raw[m][t][str(i)] for t in OTHER_TEMPS if str(i) in raw[m][t]] or [sc[m]])) for m in models}
        data.append({"scores": sc, "scores_metrics": {m: {"metric": mt[m]} for m in models}, "cost": 1})
    return data


cache = {}
out = {"datasets": {}}
for ds, d in orig["datasets"].items():
    runs = []
    for r in d["runs"]:
        budget = int(sum(r["adaptive_items"].values()))
        res = {"holdout_set": r["holdout_set"], "seed": r["seed"], "budget": budget}
        for metric in ["self", "temps"]:
            key = (ds, tuple(r["models"]), budget, metric)
            if key not in cache:
                data = to_data(ds, r["models"], metric)
                pred = confident_rankings_budgets(data, [budget], seed=r["seed"])[0]
                est = {m: model_estimate(pred[m]) for m in r["models"]}
                ranking = sorted(r["models"], key=lambda m: est[m], reverse=True)
                # administered items are returned as the observed score, everything else is a model prediction
                used = {m: int(sum(pred[m][j] == data[j]["scores"][m] for j in range(len(data)))) for m in r["models"]}
                cache[key] = {"ranking": ranking, "tau": kendall(ranking, r["gt_ranking"]), "items": used, "n_items": len(data)}
            res[metric] = cache[key]
        runs.append(res)
    out["datasets"][ds] = {"runs": runs}
    for metric in ["self", "temps"]:
        taus = [x[metric]["tau"] for x in runs]
        items = [sum(x[metric]["items"].values()) for x in runs]
        print(f"ours[{metric}] {ds}: tau={np.mean(taus):.3f} items={np.mean(items):.0f} (budget {np.mean([x['budget'] for x in runs]):.0f})", flush=True)

out["env"] = env_snapshot(HERE)
write_json(WORK / "ours.json", out)
