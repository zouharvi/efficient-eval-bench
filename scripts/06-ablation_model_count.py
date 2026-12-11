# IRT Chatbots with 4 evaluated models: vary how many models the item parameters are fitted on, and which component is used.

import json
import os

import numpy as np
import toml

import efficient_eval_bench.utils
from efficient_eval_bench.data import load_data_synth
from efficient_eval_bench.methods.irt_chatbots import _fit_2pl_irt, _irt_predict

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../")

N_EVAL = 4
POPULATIONS = [4, 16, 64, 256]
BUDGET_FRACS = np.linspace(0.1, 0.9, 9)


def run(data, models_eval, models_fit, variant, rng):
    S = np.array([[item["scores_metrics"][m]["metric"] for m in models_fit] for item in data])
    Y = (S >= S.mean()).astype(float).T
    a, b, _ = _fit_2pl_irt(Y)
    order = np.argsort(a)[::-1]
    a = np.clip(np.nan_to_num(a, nan=1.0), 0.1, 5.0)
    b = np.clip(np.nan_to_num(b, nan=0.0), -5.0, 5.0)
    truth = {m: [item["scores"][m] for item in data] for m in models_eval}
    out = []
    for frac in BUDGET_FRACS:
        k = int(frac * len(data))
        selected = rng.choice(len(data), k, replace=False).tolist() if variant.startswith("random") else order[:k].tolist()
        if variant.endswith("mean"):
            res = {m: {"items": selected, "scores": [data[i]["scores"][m] for i in selected]} for m in models_eval}
        else:
            res = {m: _irt_predict(a, b, selected, [data[i]["scores"][m] for i in selected]) for m in models_eval}
        out.append(efficient_eval_bench.utils.meta_evaluate_scores_subset(res, truth))
    return {key: float(np.nanmean([o[key] for o in out])) for key in out[0]}


rows = []
for seed in range(5):
    data = load_data_synth(seed=seed, models=256)
    models = list(data[0]["scores"])
    rng = np.random.default_rng(seed)
    for rep in range(10):
        models_eval = list(rng.choice(models, N_EVAL, replace=False))
        others = [m for m in models if m not in models_eval]
        for n_fit in POPULATIONS:
            models_fit = models_eval + list(rng.choice(others, n_fit - N_EVAL, replace=False))
            for variant in ["discrimination+irt", "discrimination+mean", "random+irt", "random+mean"]:
                r = run(data, models_eval, models_fit, variant, np.random.default_rng(rep))
                rows.append({"seed": seed, "rep": rep, "n_fit": n_fit, "variant": variant, **r})

os.makedirs("computed", exist_ok=True)
with open("computed/06-ablation_model_count.jsonl", "w") as f:
    f.write("".join(json.dumps(r) + "\n" for r in rows))

summary = {}
for variant in ["discrimination+irt", "discrimination+mean", "random+irt", "random+mean"]:
    for n_fit in POPULATIONS:
        rs = [r for r in rows if r["variant"] == variant and r["n_fit"] == n_fit]
        summary.setdefault(variant, {})[str(n_fit)] = {k: float(np.nanmean([r[k] for r in rs])) for k in ["corr_tau", "corr_wtau", "mae_model", "mae_item"]}
        print(f"{variant:22s} fit on {n_fit:3d}: " + " ".join(f"{k}={v:.3f}" for k, v in summary[variant][str(n_fit)].items()))
with open("computed/06-ablation_model_count.toml", "w") as f:
    toml.dump(summary, f)
