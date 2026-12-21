import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import scipy.special

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
import efficient_eval_bench.methods.fluid_benchmarking as fb
from efficient_eval_bench.methods import model_estimate

orig = json.loads((WORK / "orig.json").read_text())
BUDGETS = orig["budgets"]
CELLS = orig["cells"]

# our function returns only per-item predictions; record which items it administered and its (a, b)
CALLS = []


_fb_predict = fb._irt_predict


def recording_predict(a, b, items, y, *rest):
    CALLS.append((np.array(a), np.array(b), [int(i) for i in items]))
    return _fb_predict(a, b, items, y, *rest)


fb._irt_predict = recording_predict


def recover_theta(a, b, items, pred):
    # _irt_predict returns expit(a (theta - b)) on non-administered items, so theta can be read back from them
    mask = np.ones(len(a), dtype=bool)
    mask[items] = False
    p = np.asarray(pred, dtype=float)[mask]
    ok = (p > 1e-6) & (p < 1 - 1e-6) & (a[mask] > 0.1)
    if not ok.any():
        return float("nan")
    return float(np.median(b[mask][ok] + scipy.special.logit(p[ok]) / a[mask][ok]))


def to_data(Y, S, ckpts):
    data = []
    for y_col, s_col in zip(Y.T.astype(float).tolist(), S.T.tolist()):
        data.append({
            "scores": dict(zip(ckpts, y_col)),
            "scores_metrics": {m: {"metric": s} for m, s in zip(ckpts, s_col)},
            "cost": 1.0,
        })
    return data


def load(lm, b, kind):
    cell = dict(np.load(WORK / "cells" / f"{lm}__{b}.npz"))
    with np.load(WORK / "orig_runs.npz") as runs:
        items, abilities = runs[f"{kind}__{lm}__{b}__items"], runs[f"{kind}__{lm}__{b}__abilities"]
    return cell, items, abilities


def run_method(task):
    # our full method; "inj": metric built so our heuristic returns the clipped original (a, b), "heur": metric = scores
    kind, lm, b = task
    cell, o_items, o_ab = load(lm, b, f"{kind}0")
    ckpts = CELLS[f"{lm}__{b}"]["checkpoints"]
    n_models = len(ckpts)
    Y = cell["Y"]
    S = cell["S_inj"] if kind == "inj" else Y.astype(float)
    CALLS.clear()
    out = fb.fluid_benchmarking_budgets(to_data(Y, S, ckpts), [n * n_models for n in BUDGETS])
    assert len(CALLS) == len(BUDGETS) * n_models
    a, bb = CALLS[0][0], CALLS[0][1]
    param_diff = float(max(np.max(np.abs(a - cell[f"a_{kind}"])), np.max(np.abs(bb - cell[f"b_{kind}"]))))
    rows = {c: {"estimate": {}, "theta": {}, "jaccard": {}} for c in ckpts}
    for bi, n in enumerate(BUDGETS):
        for k, ckpt in enumerate(ckpts):
            _, _, items = CALLS[bi * n_models + k]
            pred = out[bi][ckpt]
            r = rows[ckpt]
            r["estimate"][n] = model_estimate(pred)
            r["theta"][n] = recover_theta(a, bb, items, pred)
            o = set(o_items[k, :n].tolist())
            r["jaccard"][n] = len(o & set(items)) / len(o | set(items))
            if n == BUDGETS[-1]:
                same = [i == j for i, j in zip(items, o_items[k].tolist())]
                r["first_diff"] = same.index(False) if False in same else len(same)
    return task, {"param_diff": param_diff, "rows": rows}


def run_estimator(task):
    # our final estimator alone, on the items the original administered (true parameters, start 0)
    _, lm, b = task
    cell, o_items, o_ab = load(lm, b, "true0")
    a, bb = cell["a_true"], cell["b_true"]
    ckpts = CELLS[f"{lm}__{b}"]["checkpoints"]
    rows = {}
    for k, ckpt in enumerate(ckpts):
        r = {"theta": {}, "estimate": {}}
        theta = 0.0
        y_all = cell["Y"][k].astype(float)
        for n in range(1, BUDGETS[-1] + 1):
            # our estimator replayed on the original's sequence, warm-started like our loop
            idx = np.sort(o_items[k, :n])
            theta = fb._ability_map(a[idx], bb[idx], y_all[idx], theta0=theta)
            if n in BUDGETS:
                items = o_items[k, :n].tolist()
                pred = _fb_predict(a, bb, items, y_all[items].tolist(), theta)
                r["theta"][n] = theta
                r["estimate"][n] = float(np.mean(pred))
        rows[ckpt] = r
    return task, {"rows": rows}


def dispatch(task):
    return run_estimator(task) if task[0] == "est" else run_method(task)


if __name__ == "__main__":
    cells = [tuple(k.split("__")) for k in CELLS]
    tasks = [(kind, lm, b) for kind in ["inj", "heur", "est"] for lm, b in cells]
    results = {}
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for (kind, lm, b), res in pool.imap_unordered(dispatch, tasks):
            results.setdefault(kind, {}).setdefault(lm, {})[b] = res
            print(f"ours {kind:4s} {lm:10s} {b:15s} {'param_diff=%.2e' % res['param_diff'] if 'param_diff' in res else ''}", flush=True)
    write_json(WORK / "ours.json", {"budgets": BUDGETS, "results": results, "env": env_snapshot(HERE)})
