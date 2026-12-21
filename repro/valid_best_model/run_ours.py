import multiprocessing
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
import efficient_eval_bench.methods.valid_best_model as vbm
from efficient_eval_bench.methods import model_estimate

SMOKE = os.environ.get("SMOKE") == "1"
FAMILIES, DELTAS = ["MMLU", "bbh"], ["0.02", "0.03"]
BATCH = 64
BUDGET = 400_000
N_SEEDS = int(os.environ.get("VBM_OURS_SEEDS", "100"))
if SMOKE:
    FAMILIES, DELTAS, BUDGET, N_SEEDS = ["bbh"], ["0.02"], 70_400, 3
# post-warm-up budgets, multiples of the batch so no batch is truncated at a grid point
GRID = list(range(0, BUDGET + 1, 6400))
WORKERS = int(os.environ.get("VBM_WORKERS", "8"))


class Scores(Mapping):
    # dict-like view of one item's column, avoids materialising 12M dict entries per run
    def __init__(self, col, index):
        self.col, self.index = col, index

    def __getitem__(self, m):
        return float(self.col[self.index[m]])

    def __iter__(self):
        return iter(self.index)

    def __len__(self):
        return len(self.index)


class Metrics(Mapping):
    def __init__(self, scores):
        self.scores = scores

    def __getitem__(self, m):
        return {"metric": self.scores[m]}

    def __iter__(self):
        return iter(self.scores)

    def __len__(self):
        return len(self.scores)


def to_data(X):
    models = [f"m{i}" for i in range(X.shape[0])]
    index = {m: i for i, m in enumerate(models)}
    data = []
    for col in X.T:
        s = Scores(col, index)
        data.append({"scores": s, "scores_metrics": Metrics(s), "cost": 1.0})
    return data, models


class Compact(np.ndarray):
    # the per-item vectors are only reduced by model_estimate (their mean); keep one number per model and budget
    def tolist(self):
        return [float(np.asarray(self).mean())] if self.ndim == 1 else super().tolist()


class NpShim:
    def __getattr__(self, k):
        return getattr(np, k)

    @staticmethod
    def where(*a):
        # only the final `pred = np.where(observed, scores_mat, _complete())` has a full-shape third argument
        out = np.where(*a)
        if len(a) == 3 and np.shape(a[2]) == np.shape(a[0]):
            return out.view(Compact)
        return out


def run_ours(X, seed, batch_frac, budgets, compact=True):
    data, models = to_data(X)
    if compact:
        vbm.np = NpShim()
    try:
        out = vbm.valid_best_model_budgets(data, budgets, batch_frac=batch_frac, seed=seed)
    finally:
        vbm.np = np
    return np.array([[model_estimate(o[m]) for m in models] for o in out])


def shim_check():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, size=(40, 1))
    X = (rng.uniform(size=(40, 300)) < p).astype(np.float32)
    b = [40 * 15 + k * 15 for k in range(0, 200, 25)]
    full = run_ours(X, 0, 15 / 300, b, compact=False)
    comp = run_ours(X, 0, 15 / 300, b, compact=True)
    return float(np.abs(full - comp).max())


G = {}


def init_worker(fam, d):
    X = np.load(WORK / f"full_{fam}_{d}.npy")
    G["X"] = X[np.load(WORK / f"testpos_{fam}_{d}.npy")].astype(np.float64)


def work(task):
    kind, seed = task
    X = G["X"]
    n_models, n_items = X.shape
    t0 = time.perf_counter()
    # matched: batch 64 as in the paper; default: our batch_frac=0.05. Both get the paper's total spend
    # (one 64-item warm-up batch per model + the bandit budget), since our budget includes the warm-up
    frac = BATCH / n_items if kind == "matched" else 0.05
    if kind == "matched":
        assert max(1, int(round(frac * n_items))) == BATCH
    est = run_ours(X, seed, frac, [n_models * BATCH + g for g in GRID])
    return kind, seed, est.argmax(axis=1), time.perf_counter() - t0


def main():
    diff = shim_check()
    print(f"ours shim check: max |estimate diff| = {diff:.2e}", flush=True)
    assert diff < 1e-9
    ctx = multiprocessing.get_context("spawn")
    out = {}
    for fam in FAMILIES:
        for d in DELTAS:
            X = np.load(WORK / f"full_{fam}_{d}.npy")[np.load(WORK / f"testpos_{fam}_{d}.npy")]
            best = int(np.argmax(X.mean(axis=1)))
            tasks = [(k, s) for s in range(N_SEEDS) for k in ["matched", "default"]]
            res = {"matched": {}, "default": {}}
            t0 = time.perf_counter()
            with ctx.Pool(WORKERS, initializer=init_worker, initargs=(fam, d)) as pool:
                for kind, seed, pred, sec in pool.imap_unordered(work, tasks):
                    res[kind][seed] = (pred, sec)
                    print(f"ours {fam} {d} {kind} seed={seed} final_top1={int(pred[-1] == best)} ({sec:.0f}s)", flush=True)
            for kind in res:
                pred = np.stack([res[kind][s][0] for s in range(N_SEEDS)])
                np.save(WORK / f"ours_top1_{fam}_{d}_{kind}.npy", (pred == best).astype(np.int8))
            out[f"{fam}_{d}"] = {"seconds": time.perf_counter() - t0, "best_arm": best,
                                 "seconds_per_seed": {k: float(np.mean([v[1] for v in res[k].values()])) for k in res}}
    write_json(WORK / "ours.json", {"grid": GRID, "batch": BATCH, "n_seeds": N_SEEDS, "smoke": SMOKE,
                                    "shim_max_diff": diff, "settings": out, "env": env_snapshot(HERE)})


if __name__ == "__main__":
    main()
