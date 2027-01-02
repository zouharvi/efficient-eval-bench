# our SySRs on the same matrices and budgets; three modes, see README
import argparse
import os
import sys
import time
from contextlib import contextmanager
from multiprocessing import Pool

import numpy as np

from common_syrs import DATASETS, HERE, N_OURS, N_PAIRED, N_SORTED, WORK, budgets_for, load_matrix

sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
import efficient_eval_bench.methods.syrs_bandit as sb
from common import env_snapshot, write_json
from efficient_eval_bench.methods import model_estimate

args = argparse.ArgumentParser()
args.add_argument("--workers", type=int, default=int(os.environ.get("SYRS_WORKERS", 8)))
args = args.parse_args()

CAPTURE = []
_successive_rejects = sb._successive_rejects


def recording_successive_rejects(Y, item_pool, nk):
    # elimination state per budget: survivor, items seen by each model at its elimination, items spent
    active, eliminated, counts, spent = _successive_rejects(Y, item_pool, nk)
    CAPTURE.append({"active": list(active), "nk": [int(counts[i]) for i in eliminated], "spent": int(spent)})
    return active, eliminated, counts, spent


sb._successive_rejects = recording_successive_rejects


class SeqRng:
    def __init__(self, seqs):
        self.seqs = iter(seqs)

    def shuffle(self, x):
        x[:] = next(self.seqs)


@contextmanager
def fixed_sequences(seqs):
    saved = np.random.default_rng
    np.random.default_rng = lambda seed=None: SeqRng(seqs)
    try:
        yield
    finally:
        np.random.default_rng = saved


_cache = {}


def matrix(ds):
    if ds not in _cache:
        _cache[ds] = (load_matrix(ds).astype(np.float64), np.load(WORK / f"orig_{ds}.npz"))
    return _cache[ds]


def build_data(acc, order):
    names = [f"m{i:03d}" for i in order]
    return names, [{"scores": dict(zip(names, col)), "scores_metrics": {}, "cost": 1.0} for col in acc[order].T.tolist()]


def job(task):
    ds, mode, r = task
    acc, orig = matrix(ds)
    n_models, n_q = acc.shape
    budgets = budgets_for(n_models, n_q)
    order = np.arange(n_models) if mode == "sorted" else np.random.default_rng(1_000_003 + r).permutation(n_models)
    names, data = build_data(acc, order)
    CAPTURE.clear()
    if mode == "paired":
        seqs = []
        for f, _ in budgets:
            head = orig[f"seq_{int(round(f * 100))}"][r]
            rest = np.setdiff1d(np.arange(n_q), head)
            seqs.append(np.r_[head, np.random.default_rng(2_000_003 + r).permutation(rest)].tolist())
        with fixed_sequences(seqs):
            out = sb.syrs_bandit_budgets(data, [b for _, b in budgets], seed=r)
    else:
        out = sb.syrs_bandit_budgets(data, [b for _, b in budgets], seed=r)
    rows = []
    for (f, b), res, cap in zip(budgets, out, CAPTURE):
        est = np.array([model_estimate(res[m]) for m in names])
        rows.append({
            "pct": f"{int(round(f * 100))}",
            "argmax_est": int(names[int(np.argmax(est))][1:]),
            "survivor": int(names[cap["active"][0]][1:]) if len(cap["active"]) == 1 else -1,
            "n_active_left": len(cap["active"]),
            "spent_phases": cap["spent"],
            "spent_total": int(sum(len(res[m]["items"]) for m in names)),
            "budget": b,
            "nk": cap["nk"] if r == 0 else None,
        })
    return ds, mode, r, rows


if __name__ == "__main__":
    tasks = [(ds, mode, r) for ds in DATASETS for mode, n in [("native", N_OURS), ("paired", N_PAIRED), ("sorted", N_SORTED)] for r in range(n)]
    # big datasets first so the pool does not end on one long tail
    size = {ds: int(np.prod(load_matrix(ds).shape)) for ds in DATASETS}
    tasks.sort(key=lambda t: -size[t[0]])
    results = {ds: {"native": {}, "paired": {}, "sorted": {}} for ds in DATASETS}
    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        for i, (ds, mode, r, rows) in enumerate(pool.imap_unordered(job, tasks, chunksize=4)):
            results[ds][mode][str(r)] = rows
            if (i + 1) % 500 == 0:
                print(f"ours {i + 1}/{len(tasks)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    write_json(WORK / "ours.json", {"n_runs": {"native": N_OURS, "paired": N_PAIRED, "sorted": N_SORTED}, "results": results,
                                    "seconds": time.perf_counter() - t0, "env": env_snapshot(HERE)})
    print(f"ours done ({time.perf_counter() - t0:.0f}s)", flush=True)
