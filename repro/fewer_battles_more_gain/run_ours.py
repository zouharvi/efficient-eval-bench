import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
from efficient_eval_bench.methods import model_estimate
from efficient_eval_bench.methods.adaptive_arena import adaptive_arena_budgets
from efficient_eval_bench.methods.arena_lite import _bradley_terry

C = np.log(10) / 400
# battles after which main.py:46 reports AUC (100 random + 100 * T)
CHECKPOINTS = [200, 300, 600, 1100]
# one battle = two generations on a fresh prompt
BUDGETS = [2 * n for n in CHECKPOINTS]
LAMBDA = 1.0

orig = json.loads((WORK / "orig.json").read_text())
R_STAR = {ds: np.load(HERE / "orig" / "data" / f"{ds}.npy") for ds in ("Chatbot", "PPE")}


def auc(x, y):
    # utils.py:29-38
    x, y = np.asarray(x), np.asarray(y)
    gt = x[:, None] > x[None, :]
    return float((gt & (y[:, None] > y[None, :])).sum() / gt.sum())


def pair_wins(battles, n):
    pw = np.zeros((n, n))
    for i, j, lab in battles:
        pw[i, j] += lab
        pw[j, i] += 1 - lab
    return pw


def laplacian(battles, r, n):
    b = np.array([(i, j) for i, j, _ in battles], dtype=int).reshape(-1, 2)
    w = expit(C * (r[b[:, 0]] - r[b[:, 1]]))
    w = w * (1 - w)
    L = np.zeros((n, n))
    np.add.at(L, (b[:, 0], b[:, 1]), -w)
    np.add.at(L, (b[:, 1], b[:, 0]), -w)
    np.add.at(L, (b[:, 0], b[:, 0]), w)
    np.add.at(L, (b[:, 1], b[:, 1]), w)
    return L


def choices(battles, r, n):
    # candidates as in selection_strategy.py:105-106 (simulation: data_num = tril, i > j), first max wins
    ii, jj = np.tril_indices(n, k=-1)
    p = expit(C * (r[ii] - r[jj]))
    w = p * (1 - p)
    L = laplacian(battles, r, n)
    # original: trace of the inverse of the grounded (last model removed) information matrix, selection_strategy.py:86-121
    traces = []
    for a, b, wk in zip(ii, jj, w):
        D = L.copy()
        D[a, a] += wk
        D[b, b] += wk
        D[a, b] -= wk
        D[b, a] -= wk
        try:
            traces.append(np.trace(np.linalg.inv(D[:-1, :-1])))
        except np.linalg.LinAlgError:
            traces.append(np.inf)
    out = {"orig_recomputed": int(np.argmin(traces))}
    Cm = np.linalg.inv(L + LAMBDA * np.eye(n))
    c = np.diag(Cm)
    # ours, adaptive_arena.py:93-103, with its diagonal recursion replaced by the exact diagonal of (lambda I + I_S)^-1
    out["ours_diag"] = int(np.argmax(w * (c[ii] ** 2 + c[jj] ** 2) / (1 + w * (c[ii] + c[jj]))))
    # exact Sherman-Morrison trace reduction on the same ridge-regularised matrix
    d = Cm[:, ii] - Cm[:, jj]
    q = c[ii] + c[jj] - 2 * Cm[ii, jj]
    out["exact_ridge"] = int(np.argmax(w * (d**2).sum(axis=0) / (1 + w * q)))
    return out, list(zip(ii.tolist(), jj.tolist()))


def to_data(S):
    models = [f"m{k}" for k in range(S.shape[1])]
    data = []
    for row in S:
        scores = dict(zip(models, row.tolist()))
        data.append({"scores": scores, "scores_metrics": {m: {"metric": scores[m]} for m in models}, "cost": 1.0})
    return data, models


estimator, selection, method = [], [], []
for run in orig["runs"]:
    rec = json.loads((WORK / "orig_runs" / f"{run['key']}.json").read_text())
    R = R_STAR[run["ds"]]
    n = len(R)
    if run["method"] == "m-ELO":
        ours_auc = [auc(R, _bradley_terry(pair_wins(rec["battles"][:k], n))) for k in CHECKPOINTS]
        estimator.append({"key": run["key"], "part": run["part"], "ds": run["ds"], "simu": run["simu"], "select": run["select"],
                          "seed": run["seed"], "orig": run["aucs"], "ours_bt": ours_auc})
    if run["select"] == "A-optim" and run["simu"]:
        agree = {"orig_recomputed": 0, "ours_diag": 0, "exact_ridge": 0}
        for st in rec["steps"]:
            ch, pairs = choices(rec["battles"][: st["n_battles"]], np.array(st["R"]), n)
            chosen = tuple(sorted(st["pair"], reverse=True))
            for k, v in ch.items():
                agree[k] += pairs[v] == chosen
        selection.append({"key": run["key"], "n_steps": len(rec["steps"]), **{k: v / max(1, len(rec["steps"])) for k, v in agree.items()}})
        print(f"selection {run['key']}: " + " ".join(f"{k}={v / max(1, len(rec['steps'])):.3f}" for k, v in agree.items()), flush=True)

for ds in sorted({r["ds"] for r in orig["runs"] if r["part"] == "items"}):
    for seed in orig["seeds"]:
        S = np.load(WORK / f"items_{ds}_{seed}.npy")
        data, models = to_data(S)
        t0 = time.perf_counter()
        outs = adaptive_arena_budgets(data, BUDGETS, seed=seed)
        aucs = [auc(R_STAR[ds], [model_estimate(o[m]) for m in models]) for o in outs]
        n_items = [len({i for m in models for i in o[m]["items"]}) for o in outs]
        method.append({"ds": ds, "seed": seed, "budgets": BUDGETS, "aucs": aucs, "items_touched": n_items, "seconds": time.perf_counter() - t0})
        print(f"ours {ds} seed={seed}: aucs={np.round(aucs, 4).tolist()} items={n_items}", flush=True)

write_json(WORK / "ours.json", {"estimator": estimator, "selection": selection, "method": method, "checkpoints": CHECKPOINTS, "env": env_snapshot(HERE)})
