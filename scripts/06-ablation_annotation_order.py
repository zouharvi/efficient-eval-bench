# Methods that take items in dataset order (= annotation order) with the original vs. shuffled item order under annotator drift.

import json
import os

import numpy as np
import toml

import efficient_eval_bench.methods
import efficient_eval_bench.utils
from efficient_eval_bench.data import _DATA, shuffle_items

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../")

METHODS = ["UCB", "Arena-Lite", "Adaptive-Arena", "Cost-Aware Gittins"]
SCENARIOS = ["base", "Annotator strict 3", "Annotator inconsistency 3"]
N_SHUFFLES = 10

rows = []
for scenario in SCENARIOS:
    for seed in range(5):
        data = _DATA[scenario](seed=seed)
        budgets = [int(b * len(data) * len(data[0]["scores"])) for b in np.linspace(0.1, 0.9, 9)]
        for method in METHODS:
            for order, shuffles in [("dataset", [None]), ("shuffled", range(N_SHUFFLES))]:
                for s in shuffles:
                    data_cur = data if s is None else shuffle_items(data, seed=s)
                    truth = {m: [item.get("scores_true", item["scores"])[m] for item in data_cur] for m in data_cur[0]["scores"]}
                    for out in efficient_eval_bench.methods.METHODS_BUDGETS[method](data_cur, budgets, seed=0):
                        r = efficient_eval_bench.utils.meta_evaluate_scores_subset(out, truth)
                        rows.append({"scenario": scenario, "seed": seed, "method": method, "order": order, **r})

with open("computed/06-ablation_annotation_order.jsonl", "w") as f:
    f.write("".join(json.dumps(r) + "\n" for r in rows))

summary = {}
for scenario in SCENARIOS:
    for method in METHODS:
        for order in ["dataset", "shuffled"]:
            rs = [r for r in rows if r["scenario"] == scenario and r["method"] == method and r["order"] == order]
            summary.setdefault(scenario, {}).setdefault(method, {})[order] = {k: float(np.nanmean([r[k] for r in rs])) for k in ["corr_tau", "corr_wtau", "mae_model", "mae_item"]}
            print(f"{scenario:28s} {method:20s} {order:9s} " + " ".join(f"{k}={v:.3f}" for k, v in summary[scenario][method][order].items()))
with open("computed/06-ablation_annotation_order.toml", "w") as f:
    toml.dump(summary, f)
