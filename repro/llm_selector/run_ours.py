import json
import multiprocessing
import os
import random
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
from efficient_eval_bench.methods.llm_selector import llm_selector_budgets

orig = json.loads((WORK / "orig.json").read_text())
N_REAL = orig["n_real"]
VARIANTS = ["native", "ensemble"]


def to_data(J, W, pool, variant):
    # baseline appended last with outcome 0 (draw with itself), as the original's zero row
    models = [f"m{i}" for i in range(J.shape[0] + 1)]
    data = []
    for q in pool:
        s = np.append(J[:, q], 0.0)
        w = np.vstack([W[:, q, :], np.zeros((1, W.shape[2]))])
        if variant == "native":
            metrics = [{f"wj{k + 1}": float(w[i, k]) for k in range(w.shape[1])} for i in range(len(models))]
        else:
            metrics = [{"wj_mean": float(w[i].mean())} for i in range(len(models))]
        data.append({"scores": dict(zip(models, s.tolist())), "scores_metrics": dict(zip(models, metrics)), "cost": 1.0})
    return models, data


def one(args):
    ds, s, variant = args
    z = np.load(WORK / f"orig_{ds}.npz")
    J, W = z["J"], z["W"]
    n = orig["datasets"][ds]["n"]
    # same pool as the original: random.seed(s); random.sample(range(n_queries), n)
    pool = random.Random(s).sample(range(J.shape[1]), n)
    models, data = to_data(J, W, pool, variant)
    M = len(models)
    wr = (np.append(J[:, pool].mean(axis=1), 0.0) + 1) / 2
    # outcomes are against the baseline (appended last); per-dataset eps from paper Table 3, as the original side uses
    e1, e2 = orig["datasets"][ds]["eps"]
    outs = llm_selector_budgets(data, [b * M for b in range(1, n + 1)], eps_loss=e1, eps_draw=e2, baseline=models[-1], seed=s)
    rng = np.random.default_rng(s)
    res = []
    for out in outs:
        est = np.array([model_estimate(out[m]) for m in models])
        chosen = int(rng.choice(np.flatnonzero(est == est.max())))
        res.append([chosen, wr[chosen]])
    order = outs[-1][models[0]]["items"]
    return ds, s, variant, res, order


if __name__ == "__main__":
    multiprocessing.set_start_method("fork", force=True)
    workers = int(os.environ.get("LLMSEL_WORKERS", "0")) or os.cpu_count()
    tasks = [(ds, s, v) for ds in orig["datasets"] for v in VARIANTS for s in range(N_REAL)]
    t0 = time.perf_counter()
    results = {ds: {v: [None] * N_REAL for v in VARIANTS} for ds in orig["datasets"]}
    first_items = {ds: {v: [] for v in VARIANTS} for ds in orig["datasets"]}
    with multiprocessing.Pool(workers) as p:
        for k, (ds, s, v, res, order) in enumerate(p.imap_unordered(one, tasks, chunksize=4)):
            results[ds][v][s] = res
            if s < 10:
                first_items[ds][v].append({"seed": s, "first_10_items": [int(i) for i in order[:10]]})
            if (k + 1) % 200 == 0:
                print(f"ours {k + 1}/{len(tasks)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    for ds in results:
        np.savez_compressed(WORK / f"ours_{ds}.npz", **{v: np.asarray(results[ds][v], dtype=float) for v in VARIANTS})
    print(f"ours done: {len(tasks)} runs in {time.perf_counter() - t0:.0f}s", flush=True)
    write_json(WORK / "ours.json", {"variants": VARIANTS, "n_real": N_REAL, "first_items": first_items, "seconds": time.perf_counter() - t0, "env": env_snapshot(HERE)})
