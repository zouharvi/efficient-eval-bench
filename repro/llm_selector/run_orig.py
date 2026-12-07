# original LLM Selector + baselines, imported from orig/methods; data loading and eps transcribed from orig/main.py and paper Table 3
import functools
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIG = HERE / "orig"
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ORIG))
from common import env_snapshot, write_json

# helper._run_parallel only passes the shared arrays to workers on Windows; fork makes them visible on macOS too
multiprocessing.set_start_method("fork", force=True)
import helper
from methods import all_methods

# paper Table 3 (arXiv:2510.09418v1): pool size n, best (eps_loss, eps_draw)
DATASETS = {
    "arena-hard": (400, (0.20, 0.40)),
    "alpacaeval": (700, (0.20, 0.40)),
    "mt-bench": (60, (0.15, 0.35)),
    "flickr30k": (500, (0.40, 0.20)),
    "bingo": (600, (0.60, 0.20)),
    "medi_qa": (140, (0.15, 0.35)),
}
NUM_METRICS = 10
SMOKE = os.environ.get("SMOKE") == "1"
N_REAL = int(os.environ.get("LLMSEL_REAL", "10" if SMOKE else "1000"))
if SMOKE:
    DATASETS = {k: DATASETS[k] for k in ["mt-bench", "medi_qa", "arena-hard"]}

workers = int(os.environ.get("LLMSEL_WORKERS", "0")) or None
helper._run_parallel = functools.partial(helper._run_parallel, max_workers=workers)


def load(ds):
    # orig/main.py:39-61; the model whose score list is null is the baseline, appended last with all-zero outcomes
    judge = json.loads((ORIG / ds / "judge.json").read_text())
    weak = json.loads((ORIG / ds / "weak_judge.json").read_text())
    names = [k for k, v in judge.items() if v is not None]
    baseline = [k for k, v in judge.items() if v is None][0]
    assert names == [k for k, v in weak.items() if v is not None]
    return np.array([judge[k] for k in names]), np.array([weak[k] for k in names]), names, baseline


WORK.mkdir(exist_ok=True)
meta = {}
for ds, (n, (e1, e2)) in DATASETS.items():
    J, W, names, baseline = load(ds)
    helper._init_globals(J, W)
    m = len(names)
    t0 = time.perf_counter()
    out = {}
    # call order and arguments as in orig/main.py:185-191
    out["random"], best = all_methods["random"](num_iterations=N_REAL, num_test_samples=n, num_models=m)
    sel = all_methods["llm_selector"](num_iterations=N_REAL, num_test_samples=n, num_models=m, num_metrics=NUM_METRICS, best_model=best, all_epsilons=[(e1, e2)])
    out["llm_selector"] = sel[(e1, e2)]
    for k in ["bradley_terry", "confidence", "uncertainty", "most_draws"]:
        out[k] = all_methods[k](num_iterations=N_REAL, num_test_samples=n, num_models=m, num_metrics=NUM_METRICS, best_model=best)
    secs = time.perf_counter() - t0
    np.savez_compressed(WORK / f"orig_{ds}.npz", J=J, W=W, **{k: np.asarray(v, dtype=float) for k, v in out.items()})
    meta[ds] = {"n": n, "eps": [e1, e2], "n_models_incl_baseline": m + 1, "n_queries": int(J.shape[1]), "baseline": baseline, "names": names, "seconds": secs}
    print(f"orig {ds}: {N_REAL} realizations, pool {n}, {m + 1} models, {secs:.0f}s", flush=True)

write_json(WORK / "orig.json", {"n_real": N_REAL, "num_metrics": NUM_METRICS, "datasets": meta, "env": env_snapshot(HERE)})
