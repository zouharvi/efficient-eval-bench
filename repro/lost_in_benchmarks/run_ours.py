import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
from efficient_eval_bench.methods import model_estimate
from efficient_eval_bench.methods.lost_in_benchmarks import _fisher_select, _fit_psn_irt, lost_in_benchmarks_budgets

SMOKE = os.environ.get("SMOKE") == "1"
EPOCHS = 2 if SMOKE else 30
SEEDS = [0] if SMOKE else [0, 1, 2]
KS = [400, 1000]
PARAMS = ["difficulty", "discrimination", "guessing", "feasibility"]
# row groups of Table 6, identified by the variance of full-benchmark accuracy (0.0434 and 0.0010 in the paper)
W_WEAK = [0, 2, 3, 4, 5, 7, 8, 9, 10, 11]
WO_WEAK = [0, 2, 3, 5, 7, 8, 11]

orig = __import__("json").loads((WORK / "orig.json").read_text())
Y = np.load(WORK / "combine.npy")
n_models, n_items = Y.shape
models = [f"m{i}" for i in range(n_models)]
data = [{"scores": dict(zip(models, col.tolist())), "scores_metrics": {m: {"metric": v} for m, v in zip(models, col.tolist())}, "cost": 1.0} for col in Y.T]
budgets = [k * n_models for k in KS]
full_acc = Y.mean(axis=1)


def as_df(a, b, c, d):
    return pd.DataFrame({"difficulty": b, "discrimination": a, "guessing": c, "feasibility": d})


def sel_stats(items):
    acc = Y[:, items].mean(axis=1)
    return {
        "items": [int(i) for i in items],
        "kendall_vs_full": float(kendalltau(acc, full_acc)[0]),
        "mae_vs_full": float(np.abs(acc - full_acc).mean()),
        "var_w_weak": float(acc[W_WEAK].var()),
        "var_wo_weak": float(acc[WO_WEAK].var()),
    }


def select(p, mean_theta):
    out = _fisher_select(data, models, n_items, n_models, budgets, p["discrimination"].values, p["difficulty"].values, p["guessing"].values, p["feasibility"].values, mean_theta)
    return {str(k): sel_stats(o[models[0]]["items"]) for k, o in zip(KS, out)}


def eq4(p, theta):
    # paper Eq. 4 at a single theta, no clipping
    a, b, c, d = (p[k].values.astype(np.float64) for k in ["discrimination", "difficulty", "guessing", "feasibility"])
    P = c + (d - c) / (1 + np.exp(-a * (theta - b)))
    return a**2 * (P - c) ** 2 * (d - P) ** 2 / ((d - c) ** 2 * P * (1 - P))


def canonical(p, X):
    # 4PL is invariant under (a, b, theta) -> -(a, b, theta) and under (a, c, d) -> (-a, d, c); map every fit to
    # harder items = lower accuracy and median a > 0. Returns the parameters and the sign applied to theta.
    q, s = p.copy(), 1.0
    if pearsonr(q["difficulty"], np.nanmean(X, axis=0))[0] > 0:
        q[["difficulty", "discrimination"]] *= -1
        s = -1.0
    if q["discrimination"].median() < 0:
        q["discrimination"] *= -1
        q[["guessing", "feasibility"]] = q[["feasibility", "guessing"]].values
    return q, s


res = {"smoke": SMOKE, "epochs": EPOCHS, "full_all_items": sel_stats(np.arange(n_items))}

# original parameters through our selection, and through Eq. 4 directly
orig_sel = {}
for seed in orig["full"]:
    p = pd.read_csv(WORK / f"orig_full_params_{seed}.csv")
    mt = float(np.mean(orig["full"][seed]["theta"]))
    s = select(p, mt)
    s["share_d_below_c"] = float((p["feasibility"] < p["guessing"]).mean())
    order = np.argsort(-eq4(p, mt), kind="stable")
    for k in KS:
        s[str(k)]["eq4_jaccard"] = len(set(order[:k]) & set(s[str(k)]["items"])) / k
    orig_sel[seed] = s
res["orig_params_our_selection"] = orig_sel

ours = {}
for seed in SEEDS:
    t = time.perf_counter()
    a, b, c, d, mt = _fit_psn_irt(Y, epochs=EPOCHS, seed=seed)
    p = as_df(a, b, c, d)
    p.to_csv(WORK / f"ours_full_params_{seed}.csv", index=False)
    pc, sign = canonical(p, Y)
    ours[str(seed)] = {
        "seconds": time.perf_counter() - t,
        "mean_theta": mt,
        "share_d_below_c": float((d < c).mean()),
        "share_a_negative": float((a < 0).mean()),
        "selection": select(p, mt),
        # diagnostic: the same fit mapped to the symmetric solution with d > c before selection
        "selection_canonical": select(pc, sign * mt),
    }
    print(f"ours full fit seed={seed}: {ours[str(seed)]['seconds']:.0f}s mean_theta={mt:.3f}", flush=True)
res["ours"] = ours

# Table 4 protocol with our fit: subsets vs full, both seed 0
ref = pd.read_csv(WORK / f"ours_full_params_{SEEDS[0]}.csv")
idx = np.load(WORK / "subset_idx.npz")
t4 = {}
for s in idx.files:
    ids = idx[s]
    a, b, c, d, _ = _fit_psn_irt(Y[:, ids], epochs=EPOCHS, seed=SEEDS[0])
    p = as_df(a, b, c, d)
    po, ro = canonical(p, Y[:, ids])[0], canonical(ref, Y)[0]
    t4[s] = {**{k: float(pearsonr(po[k], ro[k].values[ids])[0]) for k in PARAMS}, "raw": {k: float(pearsonr(p[k], ref[k].values[ids])[0]) for k in PARAMS}}
    print(f"ours table4 {s}: {t4[s]}", flush=True)
res["table4"] = t4

# the method as the benchmark calls it (always seed 0, 30 epochs)
t = time.perf_counter()
out = lost_in_benchmarks_budgets(data, budgets, method="psn")
res["end_to_end"] = {
    str(k): {**sel_stats(o[models[0]]["items"]), "estimates": [model_estimate(o[m]) for m in models]} for k, o in zip(KS, out)
}
res["end_to_end"]["seconds"] = time.perf_counter() - t
print(f"ours end-to-end: " + " ".join(f"k={k} kendall={res['end_to_end'][str(k)]['kendall_vs_full']:.4f}" for k in KS), flush=True)
res["env"] = env_snapshot(HERE)
write_json(WORK / "ours.json", res)
