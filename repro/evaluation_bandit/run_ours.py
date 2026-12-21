import argparse
import functools
import hashlib
import json
import math
import multiprocessing
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import scipy.stats

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json

import evaluation_bandit.algorithms
from efficient_eval_bench.methods import model_estimate
from efficient_eval_bench.methods.evaluation_bandit import evaluation_bandit_to_ours_budgets
from efficient_eval_bench.utils import meta_evaluate_scores_subset

args = argparse.ArgumentParser()
args.add_argument("--max-seeds", type=int, default=None)
args.add_argument("--workers", type=int, default=os.cpu_count())
args = args.parse_known_args()[0]

orig = json.loads((WORK / "orig.json").read_text())
# our registrations: "UCB" (c=sqrt(2)), "Random (uniform)", "Random (nonsquare)", "Weighted Sampling"
OURS = {
    "uniform": dict(method="uniform"),
    "uniform_nonsquare": dict(method="uniform_nonsquare"),
    "weighted_sampling_rank": dict(method="weighted_sampling"),
    "ucb_c100sqrt2": dict(method="upper_confidence_bound", c=100 * math.sqrt(2)),
    "ucb_csqrt2": dict(method="upper_confidence_bound"),
}


# transcribed from orig/evaluation_bandit/utils.py:44-52 and 75-90
def wtau(est, true):
    v = scipy.stats.weightedtau(est, true, weigher=lambda r: 1 / (r + 1) ** 2)[0]
    return 0.0 if np.isnan(v) else float(v)


def tau(est, true):
    v = scipy.stats.kendalltau(est, true, variant="b")[0]
    return 0.0 if np.isnan(v) else float(v)


@functools.lru_cache(maxsize=None)
def load_Y(cfg):
    return np.load(WORK / f"data_{cfg}.npz")["Y"]


def run_task(task):
    cfg, name, seed = task
    Y = load_Y(cfg)[orig["configs"][cfg]["seeds"].index(seed)]
    models = [f"model_{i + 1}" for i in range(Y.shape[1])]
    data = []
    for row in Y:
        scores = dict(zip(models, row.tolist()))
        data.append({"scores": scores, "scores_metrics": {m: {"metric": scores[m]} for m in models}, "cost": 1})
    true = Y.mean(axis=0)
    budgets = orig["configs"][cfg]["budgets"]
    # evaluation_bandit.uniform_nonsquare draws from the global `random`; same seed as the original side
    random.seed(orig["rng_seeds"][name][str(seed)])
    t0 = time.perf_counter()
    outs = evaluation_bandit_to_ours_budgets(data, list(budgets), seed=seed, **OURS[name])
    seconds = time.perf_counter() - t0
    r = {"wtau": [], "tau": [], "mae": [], "counts": [], "bench_corr_wtau": [], "bench_mae_model": [], "n_outputs": len(outs), "seconds": seconds}
    model_scores_all = {m: Y[:, i].tolist() for i, m in enumerate(models)}
    for out in outs:
        est = np.array([model_estimate(out[m]) for m in models])
        r["wtau"].append(wtau(est, true))
        r["tau"].append(tau(est, true))
        r["mae"].append(float(np.mean(np.abs(est - true))))
        r["counts"].append([len(out[m]["items"]) for m in models])
        bench = meta_evaluate_scores_subset(out, model_scores_all)
        r["bench_corr_wtau"].append(float(bench["corr_wtau"]))
        r["bench_mae_model"].append(float(bench["mae_model"]))
    return cfg, name, seed, r


if __name__ == "__main__":
    tasks = []
    for cfg, c in orig["configs"].items():
        seeds = c["seeds"] if args.max_seeds is None else c["seeds"][: args.max_seeds]
        tasks += [(cfg, name, s) for name in OURS for s in seeds]
    runs = {}
    with multiprocessing.Pool(args.workers) as pool:
        for cfg, name, seed, r in pool.imap_unordered(run_task, tasks):
            runs.setdefault(cfg, {}).setdefault(name, {})[str(seed)] = r
            print(f"ours {cfg} {name} seed={seed} wtau_auc={np.mean(r['wtau']):.4f} {r['seconds']:.1f}s", flush=True)

    algo_file = Path(evaluation_bandit.algorithms.__file__)
    write_json(WORK / "ours.json", {
        "runs": runs,
        "evaluation_bandit_file": str(algo_file),
        "algorithms_sha256": hashlib.sha256(algo_file.read_bytes()).hexdigest(),
        "env": env_snapshot(HERE),
    })
