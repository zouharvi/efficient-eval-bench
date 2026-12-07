import contextlib
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
from efficient_eval_bench.methods import model_estimate
from efficient_eval_bench.methods import active_testing as at

MS = [1, 2, 3, 5, 10, 15, 20, 30, 40]
N_REPLAY = 200
WORKERS = int(os.environ.get("AT_WORKERS", os.cpu_count() or 1))
O = dict(np.load(WORK / "orig.npz"))
N_RUNS = len(O["true_risk"])


def to_data(loss, q):
    # target model t carries the losses; std over the metric of (t, a, b) = (0, q, -q) is q * sqrt(2/3), so ours proposes q
    if q is None:
        return [{"scores": {"t": float(l)}, "scores_metrics": {"t": {"metric": 0.0}}, "cost": 1.0} for l in loss]
    return [{"scores": {"t": float(l), "a": 0.0, "b": 0.0},
             "scores_metrics": {"t": {"metric": 0.0}, "a": {"metric": float(v)}, "b": {"metric": -float(v)}},
             "cost": 1.0} for l, v in zip(loss, q)]


class Replay:
    def __init__(self, picks):
        self.picks = iter(picks)
        self.probs = []

    def choice(self, n, p=None):
        i = next(self.picks)
        self.probs.append(float(p[i]))
        return i


@contextlib.contextmanager
def replay(picks):
    orig = at.np.random.default_rng
    rep = Replay(picks)
    at.np.random.default_rng = lambda seed=None: rep
    try:
        yield rep
    finally:
        at.np.random.default_rng = orig


def estimates(data, budgets, seed):
    out = at.active_testing_budgets(data, budgets, seed=seed)
    return [model_estimate(o["t"]) for o in out]


def one_run(run):
    loss = O["true_loss_vals"][run]
    n_models = {"trueloss": 3, "static": 3, "onemodel": 1}
    r = {}
    for name, q in [("trueloss", loss), ("static", O["q_static"][run]), ("onemodel", None)]:
        r[name] = estimates(to_data(loss, q), [n_models[name] * m for m in MS], seed=run)
    if run < N_REPLAY:
        # replay the original's static-surrogate draws (index into the remaining list, same order as ours)
        picks = O["at_static_pmf_idx"][run]
        data = to_data(loss, O["q_static"][run])
        rep = []
        for m in MS:
            with replay(picks[:m]) as rp:
                rep.append(estimates(data, [3 * m], seed=run)[0])
        r["replay_static"] = rep
        # our acquisition probabilities of the replayed picks (largest budget covers all smaller ones)
        r["replay_probs"] = rp.probs
    return r


if __name__ == "__main__":
    t0 = time.perf_counter()
    with Pool(WORKERS) as pool:
        runs = pool.map(one_run, range(N_RUNS), chunksize=max(1, N_RUNS // (4 * WORKERS)))
    seconds = time.perf_counter() - t0
    arrays = {k: np.array([r[k] for r in runs]) for k in ["trueloss", "static", "onemodel"]}
    arrays["replay_static"] = np.array([r["replay_static"] for r in runs[:N_REPLAY]])
    arrays["replay_probs"] = np.array([r["replay_probs"] for r in runs[:N_REPLAY]])
    np.savez_compressed(WORK / "ours.npz", ms=np.array(MS), **arrays)
    for k in ["trueloss", "static", "onemodel"]:
        err = arrays[k] - O["true_risk"][:, None]
        print(f"ours {k:9s} sd@5={err[:, MS.index(5)].std():.3e} sd@40={err[:, MS.index(40)].std():.3e}", flush=True)
    write_json(WORK / "ours.json", {"ms": MS, "n_runs": N_RUNS, "n_replay": min(N_REPLAY, N_RUNS), "seconds": seconds, "env": env_snapshot(HERE)})
