# Per-method diagnostics: what the evaluated items look like (difficulty, annotation time) and per-model signed errors.

import argparse
import collections
import json
import multiprocessing
import os

import numpy as np
import scipy.stats
import toml

import efficient_eval_bench.methods
import efficient_eval_bench.utils
from efficient_eval_bench.data import _DATA

args = argparse.ArgumentParser()
args.add_argument("--rerun", action="store_true", help="Recompute even if computed/06-diagnostics.jsonl exists")
args.add_argument("--workers", type=int, default=9)
args = args.parse_args()

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../")

SCENARIOS = ["base", "4 models", "16 models", "256 models", "Item heteroscedasticity 3", "Model heteroscedasticity 3", "Annotator strict 3", "Annotator inconsistency 3", "Metric noise 2.0"]
RAW_PATH = "computed/06-diagnostics.jsonl"


def n_seeds(method):
    fn = efficient_eval_bench.methods.METHODS_BUDGETS[method]
    return (fn.keywords.get("seeds") or 1) if hasattr(fn, "keywords") else 1


def job(x):
    method, scenario, data_seed = x
    data = _DATA[scenario](seed=data_seed)
    models = list(data[0]["scores"])
    # same draws as in load_data_synth
    rs = np.random.RandomState(data_seed)
    model_latent = np.clip(rs.normal(0.70, 0.25, len(models)), 0, 1)
    item_latent = rs.normal(0, 1, len(data))
    budgets = [int(b * len(data) * len(models)) for b in np.linspace(0.1, 1.0, 10)]
    rows = []
    for s in range(n_seeds(method)):
        perm = np.random.default_rng(s).permutation(len(data)) if n_seeds(method) > 1 else np.arange(len(data))
        data_cur = [data[i] for i in perm]
        truth = {m: [item.get("scores_true", item["scores"])[m] for item in data_cur] for m in models}
        for budget_i, out in enumerate(efficient_eval_bench.methods.METHODS_BUDGETS[method](data_cur, budgets, seed=s)):
            res = efficient_eval_bench.utils.meta_evaluate_scores_subset(out, truth)
            signed, t_sel, lat_sel, sel_bias = [], [], [], []
            for m in models:
                signed.append(efficient_eval_bench.methods.model_estimate(out[m]) - np.mean(truth[m]))
                if isinstance(out[m], dict) and len(out[m]["items"]):
                    items_orig = perm[np.array(out[m]["items"])]
                    t_sel.append(np.mean(items_orig / max(1, len(data) - 1)))
                    lat_sel.append(np.mean(item_latent[items_orig]))
                    sel_bias.append(np.mean(np.array(truth[m])[out[m]["items"]]) - np.mean(truth[m]))
            rows.append({
                "method": method, "scenario": scenario, "data_seed": data_seed, "seed": s, "budget": budget_i, **res,
                "signed": [float(v) for v in signed], "model_latent": model_latent.tolist(),
                "t_sel": float(np.mean(t_sel)) if t_sel else None,
                "lat_sel": float(np.mean(lat_sel)) if lat_sel else None,
                "sel_bias": float(np.mean(sel_bias)) if sel_bias else None,
            })
    return rows


if args.rerun or not os.path.exists(RAW_PATH):
    jobs = [(m, sc, ds) for m in efficient_eval_bench.methods.METHODS_BUDGETS for sc in SCENARIOS for ds in range(5)]
    with multiprocessing.Pool(args.workers) as pool, open(RAW_PATH, "w") as f:
        for rows in pool.imap_unordered(job, jobs):
            f.write("".join(json.dumps(r) + "\n" for r in rows))

with open(RAW_PATH) as f:
    rows = [json.loads(line) for line in f]
# budget 1.0 sees all items
rows = [r for r in rows if r["budget"] < 9]
grouped = collections.defaultdict(list)
for r in rows:
    grouped[(r["method"], r["scenario"])].append(r)


def mean(method, scenario, key):
    xs = [r[key] for r in grouped[(method, scenario)] if r.get(key) is not None]
    return float(np.mean(xs)) if xs else float("nan")


def noisy_gap(r):
    # signed error of models with above-average noise minus that of the others (Model heteroscedasticity 3 uses gamma=4)
    ml = np.array(r["model_latent"])
    mult = np.exp(4 * (ml - ml.mean()) / ml.std())
    noisy = mult > mult.mean()
    signed = np.array(r["signed"])
    return float(signed[noisy].mean() - signed[~noisy].mean())


methods = sorted({k[0] for k in grouped})
summary = {"method": {}}
for m in methods:
    entry = {}
    for sc in SCENARIOS:
        entry[sc] = {k: mean(m, sc, k) for k in ["corr_tau", "corr_wtau", "mae_model", "t_sel", "lat_sel", "sel_bias"]}
        entry[sc]["bias"] = float(np.mean([np.mean(r["signed"]) for r in grouped[(m, sc)]]))
    entry["Model heteroscedasticity 3"]["noisy_gap"] = float(np.mean([noisy_gap(r) for r in grouped[(m, "Model heteroscedasticity 3")]]))
    summary["method"][m] = entry


def corr(xs, ys, fn):
    ok = [(x, y) for x, y in zip(xs, ys) if not (np.isnan(x) or np.isnan(y))]
    return {"r": float(fn(*zip(*ok)).statistic), "n": len(ok)}


S = summary["method"]
summary["item_hetero_selbias_vs_mae"] = corr([abs(S[m]["Item heteroscedasticity 3"]["sel_bias"]) for m in methods], [S[m]["Item heteroscedasticity 3"]["mae_model"] for m in methods], scipy.stats.pearsonr)
summary["model_hetero_gap_vs_dtau"] = corr(
    [abs(S[m]["Model heteroscedasticity 3"]["noisy_gap"]) for m in methods],
    [S[m]["Model heteroscedasticity 3"]["corr_tau"] - S[m]["base"]["corr_tau"] for m in methods],
    scipy.stats.spearmanr,
)
summary["strict_tsel_vs_mae"] = corr([S[m]["Annotator strict 3"]["t_sel"] for m in methods], [S[m]["Annotator strict 3"]["mae_model"] for m in methods], scipy.stats.spearmanr)

with open("computed/06-diagnostics.toml", "w") as f:
    toml.dump(summary, f)
for k in ["item_hetero_selbias_vs_mae", "model_hetero_gap_vs_dtau", "strict_tsel_vs_mae"]:
    print(k, summary[k])
