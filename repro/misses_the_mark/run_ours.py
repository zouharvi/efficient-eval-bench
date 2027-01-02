import argparse
import json
import os
import sys
from contextlib import contextmanager
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
from efficient_eval_bench.methods import model_estimate
from efficient_eval_bench.methods.misses_the_mark import misses_the_mark_budgets

args = argparse.ArgumentParser()
args.add_argument("--workers", type=int, default=int(os.environ.get("MTM_WORKERS", 8)))
args.add_argument("--self-metric-seeds", type=int, default=10)
args = args.parse_args()

SPLITS = ["interpolation", "extrapolation"]
CORESET = 50


class FixedRng:
    def __init__(self, idx):
        self.idx = np.asarray(idx)

    def choice(self, n, size, replace=True):
        assert size == len(self.idx) and not replace
        return self.idx.copy()


@contextmanager
def fixed_coreset(idx):
    # our function draws its coreset from np.random.default_rng(seed).choice; hand it the original's coreset instead
    saved = np.random.default_rng
    np.random.default_rng = lambda seed=None: FixedRng(idx)
    try:
        yield
    finally:
        np.random.default_rng = saved


def build_data(full, rows):
    names = [f"m{i}" for i in rows]
    data = []
    for col in full[rows].T.tolist():
        data.append({
            "scores": dict(zip(names, col)),
            "scores_metrics": {n: {"metric": 0.0} for n in names},
            "cost": 1.0,
        })
    return names, data


def set_metric(data, names, M):
    for item, col in zip(data, M.T.tolist()):
        sm = item["scores_metrics"]
        for n, v in zip(names, col):
            sm[n]["metric"] = v


def estimates(data, names, target_names, seed, coreset=None):
    budget = [CORESET * len(names)]
    if coreset is None:
        out = misses_the_mark_budgets(data, budget, seed=seed)[0]
    else:
        with fixed_coreset(coreset):
            out = misses_the_mark_budgets(data, budget, seed=seed)[0]
    return np.array([model_estimate(out[n]) for n in target_names])


def run_dataset(name):
    full = np.load(WORK / f"scores_{name}.npy").astype(float)
    orig = np.load(WORK / f"orig_{name}.npz")
    res, summary = {}, {}
    for split in SPLITS:
        sources, targets, coresets = orig[f"{split}_source"], orig[f"{split}_target"], orig[f"{split}_coreset"]
        # interpolation: every model is source or target; extrapolation: the middle 20% are neither and are left out
        rows = np.arange(full.shape[0]) if split == "interpolation" else np.sort(np.concatenate([sources[0], targets[0]]))
        names, data = build_data(full, rows)
        patched, native, selfm = [], [], []
        for s in range(len(sources)):
            # the original's regression features are the source models' true scores; a constant 0 metric for
            # targets is removed by Ridge's intercept, so the target's own column carries no information
            is_source = np.isin(rows, sources[s])
            set_metric(data, names, np.where(is_source[:, None], full[rows], 0.0))
            target_names = [f"m{i}" for i in targets[s]]
            patched.append(estimates(data, names, target_names, s, coresets[s]))
            native.append(estimates(data, names, target_names, s))
        # the benchmark's own setting when the metric equals the score: every model's metric column is a feature
        set_metric(data, names, full[rows])
        for s in range(min(args.self_metric_seeds, len(sources))):
            selfm.append(estimates(data, names, [f"m{i}" for i in targets[s]], s))
        res[f"{split}_patched"] = np.stack(patched)
        res[f"{split}_native"] = np.stack(native)
        res[f"{split}_selfmetric"] = np.stack(selfm) if selfm else np.zeros((0, targets.shape[1]))
        real = orig[f"{split}_real"]
        summary[split] = {
            "patched_gap_mean": float(np.abs(res[f"{split}_patched"] - real).mean()),
            "native_gap_mean": float(np.abs(res[f"{split}_native"] - real).mean()),
            "selfmetric_gap_mean": float(np.abs(res[f"{split}_selfmetric"] - real[: len(selfm)]).mean()) if selfm else float("nan"),
        }
        print(f"ours {name:14s} {split:13s} " + " ".join(f"{k}={v:.4f}" for k, v in summary[split].items()), flush=True)
    np.savez_compressed(WORK / f"ours_{name}.npz", **res)
    return name, summary


if __name__ == "__main__":
    datasets = list(json.loads((WORK / "orig.json").read_text())["datasets"])
    # largest matrices first so they do not end up as stragglers
    datasets.sort(key=lambda d: -(WORK / f"scores_{d}.npy").stat().st_size)
    with Pool(max(1, min(args.workers, len(datasets)))) as pool:
        summaries = dict(pool.map(run_dataset, datasets, chunksize=1))
    write_json(WORK / "ours.json", {"datasets": summaries, "self_metric_seeds": args.self_metric_seeds, "env": env_snapshot(HERE)})
