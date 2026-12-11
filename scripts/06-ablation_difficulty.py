# Pure difficulty-skewed selection (hardest/easiest items by true latent, same items for all models) vs random selection, under heteroscedastic noise.

import json
import os

import numpy as np
import toml

import efficient_eval_bench.utils
from efficient_eval_bench.data import _DATA

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../")

SCENARIOS = ["base", "Item heteroscedasticity 1", "Item heteroscedasticity 2", "Item heteroscedasticity 3", "Model heteroscedasticity 1", "Model heteroscedasticity 2", "Model heteroscedasticity 3"]
SELECTORS = ["random", "hardest half", "easiest half"]
BUDGET_FRACS = np.linspace(0.1, 0.9, 9)

rows = []
for scenario in SCENARIOS:
    for seed in range(5):
        data = _DATA[scenario](seed=seed)
        models = list(data[0]["scores"])
        # same draws as in load_data_synth
        rs = np.random.RandomState(seed)
        rs.normal(size=len(models))
        item_latent = rs.normal(size=len(data))
        truth = {m: [item["scores"][m] for item in data] for m in models}
        for selector in SELECTORS:
            rng = np.random.default_rng(seed)
            # candidate pool: all items, or the harder/easier half
            pool = {"random": np.arange(len(data)), "hardest half": np.argsort(item_latent)[: len(data) // 2], "easiest half": np.argsort(item_latent)[len(data) // 2 :]}[selector]
            for frac in BUDGET_FRACS:
                k = min(int(frac * len(data)), len(pool))
                items = rng.choice(pool, k, replace=False).tolist()
                res = {m: {"items": items, "scores": [data[i]["scores"][m] for i in items]} for m in models}
                r = efficient_eval_bench.utils.meta_evaluate_scores_subset(res, truth)
                rows.append({"scenario": scenario, "seed": seed, "selector": selector, "budget_frac": float(frac), **r})

with open("computed/06-ablation_difficulty.jsonl", "w") as f:
    f.write("".join(json.dumps(r) + "\n" for r in rows))

summary = {}
for scenario in SCENARIOS:
    print(scenario)
    for selector in SELECTORS:
        rs_ = [r for r in rows if r["scenario"] == scenario and r["selector"] == selector]
        summary.setdefault(scenario, {})[selector] = {k: float(np.nanmean([r[k] for r in rs_])) for k in ["corr_tau", "corr_wtau", "mae_model", "mae_item"]}
        print(f"  {selector:14s} " + " ".join(f"{k}={v:.3f}" for k, v in summary[scenario][selector].items()))
with open("computed/06-ablation_difficulty.toml", "w") as f:
    toml.dump(summary, f)
