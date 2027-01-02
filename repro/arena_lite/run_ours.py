import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
from efficient_eval_bench.methods import model_estimate
from efficient_eval_bench.methods.arena_lite import _bradley_terry, arena_lite_budgets

orig = json.loads((WORK / "orig.json").read_text())
sc = np.load(WORK / "scores.npz")
S, models = sc["S"], [str(m) for m in sc["models"]]
n_items, n_models = S.shape
sizes, n_trials = orig["sizes"], orig["n_trials"]
orig_matches = np.load(WORK / "orig_matches.npz")


def to_data(S_perm):
    data = []
    for row in S_perm:
        scores = dict(zip(models, row.tolist()))
        data.append({"scores": scores, "scores_metrics": {m: {"metric": scores[m]} for m in models}, "cost": 1.0})
    return data


def pair_wins_from(matches):
    pw = np.zeros((n_models, n_models))
    for _, a, b, a_won, _ in matches:
        if a_won:
            pw[a, b] += 1
        else:
            pw[b, a] += 1
    return pw


t0 = time.perf_counter()
trials = {}
for seed in range(n_trials):
    perm = np.random.default_rng(seed).permutation(n_items)
    data = to_data(S[perm])
    budgets = [X * n_models for X in sizes]
    outs = arena_lite_budgets(data, budgets, seed=seed)
    for X, out in zip(sizes, outs):
        key = f"{seed}_{X}"
        est = np.array([model_estimate(out[m]) for m in models])
        n_items_seen = len(set(i for m in models for i in out[m]["items"]))
        # component: our Bradley-Terry fit on the original's tournament matches (as recorded, ties logged as B wins)
        bt_on_orig = _bradley_terry(pair_wins_from(orig_matches[key]))
        trials[key] = {
            "seed": seed, "X": X, "estimate": est.tolist(), "n_items_seen": n_items_seen,
            "n_evals": int(sum(len(out[m]["items"]) for m in models)), "bt_on_orig_matches": bt_on_orig.tolist(),
        }
    print(f"ours seed {seed}: {time.perf_counter() - t0:.0f}s", flush=True)

write_json(WORK / "ours.json", {"trials": trials, "seconds": time.perf_counter() - t0, "env": env_snapshot(HERE)})
