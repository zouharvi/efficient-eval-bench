# original tinyBenchmarks anchor-point pipeline, transcribed from orig/tutorials/anchor_points.ipynb
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import pairwise_distances

HERE = Path(__file__).resolve().parent
TUT = HERE / "orig" / "tutorials"
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(TUT))
from common import env_snapshot, write_json
from utils import create_responses, prepare_data, scenarios

N_ANCHORS = 100
# 42 is the notebook's random_state, the rest give seed variance
SEEDS = [42, 0, 1, 2, 3]

with open(TUT / "data" / "lb.pickle", "rb") as f:
    data = pickle.load(f)
scenarios_position, subscenarios_position = prepare_data(scenarios, data)
Y = create_responses(scenarios, data)

balance_weights = np.ones(Y.shape[1])
N = len(scenarios_position["mmlu"])
n_sub = len(scenarios["mmlu"])
for sub in scenarios["mmlu"]:
    n_i = len(subscenarios_position["mmlu"][sub])
    balance_weights[subscenarios_position["mmlu"][sub]] = N / (n_sub * n_i)

Y_test, Y_train = Y[:100], Y[100:]
# same as load_irt_parameters in orig/tutorials/irt.py, inlined to avoid its jsonlines import
with open(TUT / "data" / "irt_model" / "best_parameters.json") as f:
    params = json.load(f)
A = np.array(params["disc"]).T[None, :, :]
B = np.array(params["diff"]).T[None, :, :]
X_irt = np.vstack((A.squeeze(), B.squeeze().reshape((1, -1)))).T


def select_anchors(scenario, clustering, seed):
    pos = scenarios_position[scenario]
    w = balance_weights[pos] / balance_weights[pos].sum()
    X = Y_train[:, pos].T if clustering == "correct." else X_irt[pos]
    km = KMeans(n_clusters=N_ANCHORS, n_init="auto", random_state=seed).fit(X, sample_weight=w)
    idx = pairwise_distances(km.cluster_centers_, X, metric="euclidean").argmin(axis=1)
    anchor_w = np.array([w[km.labels_ == c].sum() for c in range(N_ANCHORS)])
    return idx, anchor_w


def mae(scenario, idx, anchor_w):
    pos = scenarios_position[scenario]
    Y_anchor = Y_test[:, pos][:, idx]
    y_true = (balance_weights * Y_test)[:, pos].mean(axis=1)
    return float(np.abs((Y_anchor * anchor_w).sum(axis=1) - y_true).mean()), float(np.abs(Y_anchor.mean(axis=1) - y_true).mean())


results = {}
for clustering in ["irt", "correct."]:
    for seed in SEEDS:
        for scenario in scenarios:
            idx, anchor_w = select_anchors(scenario, clustering, seed)
            mae_w, mae_unw = mae(scenario, idx, anchor_w)
            results.setdefault(clustering, {}).setdefault(str(seed), {})[scenario] = {
                "mae_weighted": mae_w,
                "mae_unweighted": mae_unw,
                "anchors": idx.tolist(),
            }
            print(f"orig {clustering:9s} seed={seed:2d} {scenario:25s} mae_w={mae_w:.4f} mae_unw={mae_unw:.4f}", flush=True)

np.savez_compressed(WORK / "inputs.npz", Y=Y, balance_weights=balance_weights)
(WORK / "positions.json").write_text(json.dumps({s: np.asarray(p).tolist() for s, p in scenarios_position.items()}))
write_json(WORK / "orig.json", {"results": results, "n_models": int(Y.shape[0]), "n_items": int(Y.shape[1]), "env": env_snapshot(HERE)})
