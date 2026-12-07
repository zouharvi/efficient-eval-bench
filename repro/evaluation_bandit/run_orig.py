# original evaluation-bandit simulation (orig/scripts/03a-synth_compute.py) on its synthetic homoscedastic data
import argparse
import concurrent.futures
import hashlib
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "orig"))
from common import env_snapshot, write_json

import evaluation_bandit
from evaluation_bandit import algorithms, estimators, simulation, utils

assert Path(evaluation_bandit.__file__).resolve().is_relative_to(HERE / "orig"), evaluation_bandit.__file__

args = argparse.ArgumentParser()
args.add_argument("--max-seeds", type=int, default=None)
args.add_argument("--workers", type=int, default=os.cpu_count())
args = args.parse_known_args()[0]

# homo100 = 03a as released (load_data_synth default models=100); homo50 = paper App. C.4 text (|M|=50);
# wmtlike = paper's average WMT campaign size (15 models, 570 items), where our batch size is 2/3 of the models
CONFIGS = {"homo100": (100, 500, 40), "homo50": (50, 500, 100), "wmtlike": (15, 570, 100)}
BUDGETS = np.linspace(0.1, 1.0, 20, dtype=float)
METHODS = ["uniform", "uniform_nonsquare", "weighted_sampling_rank", "ucb_c100sqrt2", "ucb_csqrt2"]


def sampling_rank(ys, rank, total):
    return 1 / (rank + 1)


def method_fn(name):
    if name == "uniform":
        return algorithms.uniform, {}
    if name == "uniform_nonsquare":
        return algorithms.uniform_nonsquare, {}
    if name == "weighted_sampling_rank":
        return algorithms.weighted_sampling, dict(sampling_fn=sampling_rank, estimator_fn=estimators.mean)
    if name == "ucb_c100sqrt2":
        # what 03a runs (algorithms.py:347 default) and hence what produced the paper's UCB numbers
        return algorithms.upper_confidence_bound, dict(c=100 * math.sqrt(2), topk=1, estimator_fn=estimators.mean)
    if name == "ucb_csqrt2":
        # gamma = sqrt(2) as stated in the paper, Sec. 5.1; same as our default
        return algorithms.upper_confidence_bound, dict(c=math.sqrt(2), topk=1, estimator_fn=estimators.mean)
    raise ValueError(name)


def rng_seed(seed, name):
    return 1000 * seed + METHODS.index(name)


def make_data(cfg, seed):
    n_models, n_items, _ = CONFIGS[cfg]
    data = utils.load_data_synth(seed=seed, models=n_models, items=n_items, heteroscedastic=False)
    # the "random" sorter of simulation.py:179-218 (cost=1, a single domain) is an unseeded shuffle; seeded here
    order = list(range(len(data)))
    random.Random(seed).shuffle(order)
    return utils.data_humanscores_only([data[i] for i in order])


def run_task(task):
    cfg, name, seed = task
    data = make_data(cfg, seed)
    models = list(data[0]["scores"])
    true = {m: float(np.mean([x["scores"][m] for x in data])) for m in models}
    fn, kwargs_fn = method_fn(name)
    # the original algorithms draw from the global `random` module without seeding
    random.seed(rng_seed(seed, name))
    t0 = time.perf_counter()
    out = simulation._simulate((seed, cfg, data, fn, kwargs_fn, estimators.mean, BUDGETS, ["tau"]))
    seconds = time.perf_counter() - t0
    return cfg, name, seed, {
        "wtau": [float(o["wtau"]) for o in out],
        "tau": [float(o["tau"]) for o in out],
        "mae": [float(np.mean([abs(o["model_estimates"][m] - true[m]) for m in models])) for o in out],
        "counts": [[int(o["model_estimates_count"][m]) for m in models] for o in out],
        "n_outputs": len(out),
        "seconds": seconds,
    }


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    configs = {}
    tasks = []
    for cfg, (n_models, n_items, n_seeds) in CONFIGS.items():
        seeds = list(range(n_seeds if args.max_seeds is None else min(n_seeds, args.max_seeds)))
        Y = np.array([[[x["scores"][m] for m in x["scores"]] for x in make_data(cfg, s)] for s in seeds])
        np.savez_compressed(WORK / f"data_{cfg}.npz", Y=Y)
        configs[cfg] = {"n_models": n_models, "n_items": n_items, "seeds": seeds, "budgets": [int(n_items * n_models * b) for b in BUDGETS]}
        tasks += [(cfg, name, s) for name in METHODS for s in seeds]
    # slow pure-python methods on the largest data first
    tasks.sort(key=lambda t: -(CONFIGS[t[0]][0] * CONFIGS[t[0]][1] * (t[1] not in ("uniform", "uniform_nonsquare"))))

    runs = {}
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (cfg, name, seed, r) in enumerate(ex.map(run_task, tasks, chunksize=1)):
            runs.setdefault(cfg, {}).setdefault(name, {})[str(seed)] = r
            print(f"orig [{i + 1}/{len(tasks)}] {cfg} {name} seed={seed} wtau_auc={np.mean(r['wtau']):.4f} {r['seconds']:.0f}s elapsed={time.perf_counter() - t0:.0f}s", flush=True)

    write_json(WORK / "orig.json", {
        "configs": configs,
        "methods": METHODS,
        "rng_seeds": {name: {str(s): rng_seed(s, name) for s in range(max(c[2] for c in CONFIGS.values()))} for name in METHODS},
        "algorithms_sha256": hashlib.sha256(Path(algorithms.__file__).read_bytes()).hexdigest(),
        "runs": runs,
        "env": env_snapshot(HERE),
    })
