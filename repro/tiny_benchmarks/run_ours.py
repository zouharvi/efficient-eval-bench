import argparse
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
from efficient_eval_bench.methods.tiny_benchmarks import _kmeans, tiny_benchmarks_budgets

args = argparse.ArgumentParser()
# our _fit_irt has no analytic gradient, so expect many hours per scenario
args.add_argument("--our-irt-scenarios", nargs="*", default=[])
args = args.parse_args()

N_ANCHORS = 100
SEEDS = [42, 0, 1, 2, 3]

inputs = np.load(WORK / "inputs.npz")
Y, balance_weights = inputs["Y"], inputs["balance_weights"]
positions = {s: np.array(p) for s, p in json.loads((WORK / "positions.json").read_text()).items()}
Y_test, Y_train = Y[:100], Y[100:]


def y_true(pos):
    return (balance_weights * Y_test)[:, pos].mean(axis=1)


def to_data(Y_sub):
    models = [f"m{i}" for i in range(Y_sub.shape[0])]
    data = []
    for col in Y_sub.T:
        scores = dict(zip(models, col.tolist()))
        data.append({"scores": scores, "scores_metrics": {m: {"metric": scores[m]} for m in models}, "cost": 1.0})
    return data


def run_full(Y_sub, seed, method):
    out = tiny_benchmarks_budgets(to_data(Y_sub), [N_ANCHORS * Y_sub.shape[0]], method=method, seed=seed)[0]
    y_hat = np.array([model_estimate(out[f"m{i}"]) for i in range(Y_sub.shape[0])])
    return y_hat


results = {}
for scenario, pos in positions.items():
    yt = y_true(pos)
    for seed in SEEDS:
        r = {}
        # our clustering helper under the original protocol (fit on train models, evaluate on test models)
        idx, labels = _kmeans(Y_train[:, pos].T, N_ANCHORS, seed=seed)
        Y_anchor = Y_test[:, pos][:, idx]
        r["helpers_unweighted"] = float(np.abs(Y_anchor.mean(axis=1) - yt).mean())
        # same, with our cluster-share weights: our estimator under the original protocol
        w = np.bincount(labels, minlength=N_ANCHORS) / len(pos)
        r["helpers_weighted"] = float(np.abs(Y_anchor @ w - yt).mean())
        r["helpers_anchors"] = [int(i) for i in idx]

        # the full method as the benchmark calls it: all 395 models (test models leak into clustering)
        y_hat = run_full(Y[:, pos], seed, "clustering")[:100]
        r["full_all_models"] = float(np.abs(y_hat - yt).mean())

        # the full method on the 100 test models only (select and evaluate on the same models)
        r["full_test_models"] = float(np.abs(run_full(Y_test[:, pos], seed, "clustering") - yt).mean())

        results.setdefault(str(seed), {})[scenario] = r
        print(f"ours seed={seed:2d} {scenario:25s} " + " ".join(f"{k}={v:.4f}" for k, v in r.items() if isinstance(v, float)), flush=True)

irt_results = {}
for scenario in args.our_irt_scenarios:
    pos = positions[scenario]
    t0 = time.perf_counter()
    y_hat = run_full(Y_test[:, pos], 42, "irt")
    irt_results[scenario] = {"full_test_models": float(np.abs(y_hat - y_true(pos)).mean()), "seconds": time.perf_counter() - t0}
    print(f"ours irt {scenario}: {irt_results[scenario]}", flush=True)

write_json(WORK / "ours.json", {"results": results, "irt": irt_results, "env": env_snapshot(HERE)})
