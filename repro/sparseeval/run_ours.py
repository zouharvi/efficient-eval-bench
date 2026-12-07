# usage: run_ours.py select <dataset> | run_ours.py cross <dataset>
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau
from sklearn.linear_model import RidgeCV

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
from efficient_eval_bench.methods import model_estimate
from efficient_eval_bench.methods.sparseeval import sparseeval_budgets

N_ANCHORS = 100
SEEDS = [42, 0, 1, 2, 3]

stage, ds = sys.argv[1], sys.argv[2]
prep = np.load(WORK / f"{ds}.npz")
Y, perm = prep["Y"].astype(float), prep["perm"]
# main() split (gd_cluster_mlp.py:299-313): 200 test, 200 valid, rest train
test, train = perm[:200], perm[400:]
Y_test, Y_train = Y[test], Y[train]
y_test = Y_test.mean(axis=1)


class Column(Mapping):
    # one item's scores as a lazy {model: score} view, so 5000 x 14000 matrices need no dicts
    def __init__(self, Y_sub, j, names, metric):
        self.Y, self.j, self.names, self.metric = Y_sub, j, names, metric

    def __getitem__(self, m):
        v = float(self.Y[int(m[1:]), self.j])
        return {"metric": v} if self.metric else v

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)


def to_data(Y_sub):
    # metric = score: the original supervises on the true scores of the training models
    names = [f"m{i}" for i in range(Y_sub.shape[0])]
    return [{"scores": Column(Y_sub, j, names, False), "scores_metrics": Column(Y_sub, j, names, True), "cost": 1.0} for j in range(Y_sub.shape[1])]


def run_ours(Y_sub, seed):
    out = sparseeval_budgets(to_data(Y_sub), [N_ANCHORS * Y_sub.shape[0]], seed=seed)[0]
    return out["m0"]["items"], np.array([model_estimate(out[f"m{i}"]) for i in range(Y_sub.shape[0])])


def ridge_test(anchors):
    # our final aggregator (sparseeval.py:96), fitted on the training models and applied to the test models
    rgs = RidgeCV(alphas=np.logspace(-4, 2, 13)).fit(Y_train[:, anchors], Y_train.mean(axis=1))
    pred = rgs.predict(Y_test[:, anchors])
    return {"mae": float(np.abs(pred - y_test).mean()), "tau": float(kendalltau(y_test, pred)[0]), "alpha": float(rgs.alpha_)}


def score(pred):
    return {"mae": float(np.abs(pred - y_test).mean()), "tau": float(kendalltau(y_test, pred)[0])}


if stage == "select":
    out = {"dataset": ds, "protocol": {}}
    for seed in SEEDS:
        t0 = time.perf_counter()
        anchors, est_train = run_ours(Y_train, seed)
        r = ridge_test(anchors)
        r["anchors"] = [int(i) for i in anchors]
        r["train_in_sample_mae"] = float(np.abs(est_train - Y_train.mean(axis=1)).mean())
        r["seconds"] = time.perf_counter() - t0
        out["protocol"][str(seed)] = r
        print(f"ours protocol {ds} seed={seed}: mae={r['mae']:.5f} tau={r['tau']:.4f} alpha={r['alpha']:g} ({r['seconds']:.0f}s)", flush=True)
    # as the benchmark calls it (metric = score on the evaluated models themselves): fit is in-sample, informational
    _, est = run_ours(Y, 42)
    out["full_all_models"] = score(est[test])
    _, est = run_ours(Y_test, 42)
    out["full_test_models"] = score(est)
    print(f"ours full {ds}: all={out['full_all_models']} test={out['full_test_models']}", flush=True)
    out["env"] = env_snapshot(HERE)
    write_json(WORK / f"ours_{ds}.json", out)
else:
    assert stage == "cross", stage
    orig = json.loads((WORK / f"orig_{ds}.json").read_text())
    ridge_on_orig = [ridge_test(r["anchors"]) for r in orig["main_runs"]]
    print(f"ours ridge on orig anchors {ds}: mae={np.mean([r['mae'] for r in ridge_on_orig]):.5f}", flush=True)
    write_json(WORK / f"cross_{ds}.json", {"ridge_on_orig": ridge_on_orig})
