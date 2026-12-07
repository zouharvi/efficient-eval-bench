# original Fluid Benchmarking (orig/fluid_benchmarking/engine.py, imported) on the released checkpoint responses
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.special

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "orig"))
from common import env_snapshot, write_json
from fluid_benchmarking import config, engine, indexing

N_MAX = 500
BUDGETS = [10, 20, 50, 100, 200, 500]
# ranges our fluid_benchmarking.py:36-41 can express: a = clip(4 std, 0.5, 3), b = -logit(clip(mean, 0.05, 0.95))
A_RANGE = (0.5, 3.0)
B_RANGE = (-2.94, 2.94)
# printed in orig/notebooks/demo.ipynb, cell 8 (olmo2-7b, hellaswag, last checkpoint, start_ability=0, map)
DEMO_ABILITIES = [0.404, 0.818, 1.035, 1.357, 1.587]
DEMO_ITEMS = ["hellaswag_760", "hellaswag_3081", "hellaswag_3518", "hellaswag_8158", "hellaswag_347"]


def our_params(S):
    # transcription of efficient_eval_bench/methods/fluid_benchmarking.py:36-41, S is (n_models, n_items)
    item_means = np.clip(np.mean(S, axis=0), 0.05, 0.95)
    b = -scipy.special.logit(item_means)
    a = np.clip(np.std(S, axis=0) * 4.0, 0.5, 3.0)
    return a, b


def injected_metric(a, b, n_models):
    # a metric matrix whose per-item mean / std make our heuristic return the clipped original (a, b)
    z = np.arange(n_models, dtype=float)
    z = (z - z.mean()) / z.std()
    a_c, b_c = np.clip(a, *A_RANGE), np.clip(b, *B_RANGE)
    return scipy.special.expit(-b_c)[None, :] + (a_c / 4.0)[None, :] * z[:, None]


def like_ours(S):
    # same construction and memory layout as fluid_benchmarking.py:28-31
    return np.array(S.T.tolist(), dtype=float).T


irt = {b: pd.read_csv(DATA / "irt_models" / f"{b}.csv", index_col=0) for b in config.BENCHMARKS}
oll = json.loads((DATA / "open_llm_leaderboard_results.json").read_text())
start_paper = {b: float(np.mean(list(oll[b]["ability"].values()))) for b in config.BENCHMARKS}

CELLS = {}
for lm in config.LMS:
    # binarisation as orig/fluid_benchmarking/datasets.py:32
    res = pd.read_csv(DATA / "lm_eval_results" / f"{lm}.csv", index_col=0).ge(0.5).astype(int)
    for b in config.BENCHMARKS:
        r = indexing.filter_benchmark(res, b)
        assert (r.index == irt[b].index).all()
        assert list(irt[b].columns[:2]) == ["a", "b"]
        Y = r.to_numpy().T.astype(np.int8)
        a_true, b_true = irt[b]["a"].to_numpy(float), irt[b]["b"].to_numpy(float)
        S_inj = injected_metric(a_true, b_true, Y.shape[0])
        a_inj, b_inj = our_params(like_ours(S_inj))
        a_heur, b_heur = our_params(like_ours(Y.astype(float)))
        CELLS[(lm, b)] = {
            "Y": Y, "checkpoints": list(r.columns), "items": list(r.index), "S_inj": S_inj,
            "params": {"true": (a_true, b_true), "inj": (a_inj, b_inj), "heur": (a_heur, b_heur)},
        }
        print(f"loaded {lm:10s} {b:15s} checkpoints={Y.shape[0]:3d} items={Y.shape[1]:5d}", flush=True)

# name -> (item parameters, start ability)
CONFIGS = {
    "paper": ("true", "paper"),
    "true0": ("true", 0.0),
    "inj0": ("inj", 0.0),
    "heur0": ("heur", 0.0),
}


def run_cell(task):
    name, lm, b = task
    cell = CELLS[(lm, b)]
    pkey, start = CONFIGS[name]
    a, bb = cell["params"][pkey]
    irt_model = np.stack([a, bb], axis=1)
    start = start_paper[b] if start == "paper" else start
    items, abilities = [], []
    for y in cell["Y"]:
        out = engine.run_fluid_benchmarking(
            lm_responses=y.astype(float), irt_model=irt_model, start_ability=start, n_max=N_MAX, method="map"
        )
        items.append(out["items_fb"])
        abilities.append(out["abilities_fb"])
    return task, np.array(items, dtype=np.int32), np.array(abilities, dtype=float)


def plugin(a, b, theta, items, y):
    pred = scipy.special.expit(a * (theta - b))
    pred[items] = y[items]
    return float(pred.mean())


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    (WORK / "cells").mkdir(exist_ok=True)
    for (lm, b), cell in CELLS.items():
        p = cell["params"]
        np.savez(
            WORK / "cells" / f"{lm}__{b}.npz", Y=cell["Y"], S_inj=cell["S_inj"],
            a_true=p["true"][0], b_true=p["true"][1], a_inj=p["inj"][0], b_inj=p["inj"][1],
            a_heur=p["heur"][0], b_heur=p["heur"][1],
        )

    tasks = [(name, lm, b) for name in CONFIGS for (lm, b) in CELLS]
    runs = {}
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for task, items, abilities in pool.imap_unordered(run_cell, tasks):
            runs[task] = (items, abilities)
            print(f"orig {task[0]:6s} {task[1]:10s} {task[2]:15s} done", flush=True)

    np.savez(
        WORK / "orig_runs.npz",
        **{f"{n}__{lm}__{b}__items": v[0] for (n, lm, b), v in runs.items()},
        **{f"{n}__{lm}__{b}__abilities": v[1] for (n, lm, b), v in runs.items()},
    )

    summary = {}
    for (name, lm, b), (items, abilities) in runs.items():
        cell = CELLS[(lm, b)]
        a, bb = cell["params"][CONFIGS[name][0]]
        rows = {}
        for k, ckpt in enumerate(cell["checkpoints"]):
            y = cell["Y"][k].astype(float)
            rows[ckpt] = {
                "full_accuracy": float(y.mean()),
                "ability": {n: float(abilities[k, n - 1]) for n in BUDGETS},
                "plugin": {n: plugin(a, bb, abilities[k, n - 1], items[k, :n], y) for n in BUDGETS},
                "irt_only": {n: float(scipy.special.expit(a * (abilities[k, n - 1] - bb)).mean()) for n in BUDGETS},
            }
        summary.setdefault(name, {}).setdefault(lm, {})[b] = rows

    # env check 1: the demo notebook printout
    cell = CELLS[("olmo2-7b", "hellaswag")]
    items, abilities = runs[("true0", "olmo2-7b", "hellaswag")]
    demo = {
        "abilities": [round(float(x), 3) for x in abilities[-1, :5]],
        "items": [cell["items"][i] for i in items[-1, :5]],
        "checkpoint": cell["checkpoints"][-1],
    }
    demo["ok"] = demo["abilities"] == DEMO_ABILITIES and demo["items"] == DEMO_ITEMS

    # env check 2: the released results/experiments.jsonl (paper runs, start ability = mean Open LLM Leaderboard ability)
    n_rows, n_same_items, n_missing, max_abil_diff = 0, 0, 0, 0.0
    with open(HERE / "orig" / "results" / "experiments.jsonl") as f:
        for line in f:
            row = json.loads(line)
            key = (row["lm"], row["benchmark"])
            if key not in CELLS or row["checkpoint"] not in CELLS[key]["checkpoints"]:
                n_missing += 1
                continue
            k = CELLS[key]["checkpoints"].index(row["checkpoint"])
            items, abilities = runs[("paper", *key)]
            n_rows += 1
            if list(items[k]) == list(row["items_fb"]):
                n_same_items += 1
                max_abil_diff = max(max_abil_diff, float(np.max(np.abs(abilities[k] - np.array(row["abilities_fb"])))))
    released = {"rows": n_rows, "rows_same_items": n_same_items, "rows_missing": n_missing,
                "max_ability_diff_on_same_items": max_abil_diff}
    print("demo:", demo, flush=True)
    print("released:", released, flush=True)

    meta = {f"{lm}__{b}": {"checkpoints": c["checkpoints"], "n_items": len(c["items"])} for (lm, b), c in CELLS.items()}
    clipped = {
        b: {"frac_a_clipped": float(np.mean((irt[b]["a"] < A_RANGE[0]) | (irt[b]["a"] > A_RANGE[1]))),
            "frac_b_clipped": float(np.mean((irt[b]["b"] < B_RANGE[0]) | (irt[b]["b"] > B_RANGE[1])))}
        for b in config.BENCHMARKS
    }
    write_json(WORK / "orig.json", {
        "budgets": BUDGETS, "start_paper": start_paper, "demo": demo, "released": released, "clipped": clipped,
        "cells": meta, "summary": summary, "env": env_snapshot(HERE),
    })
