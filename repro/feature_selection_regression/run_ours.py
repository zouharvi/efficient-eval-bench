import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
from efficient_eval_bench.methods import model_estimate
from efficient_eval_bench.methods.feature_selection_regression import MRMRPred, feature_selection_regression_budgets

REGRESSORS = {"mrmr_plus": "ridge", "mrmr_pp": "kernel_ridge"}
WORKERS = int(os.environ.get("FSR_WORKERS", 8))


def ours_class(src, tgt, coreset_size, seed, regressor, fixed=None, **kw):
    # MRMRPred under the original protocol: select and fit on source models, predict target models
    m = MRMRPred(method="miq", regressor=regressor, **kw)
    if fixed is None:
        m.fit(src, coreset_size=coreset_size, seed=seed)
        c = m.get_coreset()
    else:
        m._binary = MRMRPred._is_binary_scores(src)
        c = np.asarray(fixed)
    m.fit_regressor(src[:, c], src.mean(-1))
    return np.asarray(c), m.predict(tgt[:, c]), m.predict(src[:, c])


def build_data(S):
    names = [f"m{i}" for i in range(len(S))]
    data = [
        {"scores": dict(zip(names, col)), "scores_metrics": {n: {"metric": v} for n, v in zip(names, col)}, "cost": 1.0}
        for col in S.T.tolist()
    ]
    return names, data


def ours_wrapper(S, coreset_size, regressor, seed=0):
    # the benchmark entry point; metric = true score, so every model in S is a source model
    names, data = build_data(S)
    out = feature_selection_regression_budgets(data, [coreset_size * len(names)], method="miq", regressor=regressor, seed=seed)[0]
    return np.array(out[names[0]]["items"]), np.array([model_estimate(out[n]) for n in names])


def run_dataset(name):
    scores32 = np.load(WORK / f"scores_{name}.npy")
    scores = scores32.astype(np.float64)
    o = np.load(WORK / f"orig_{name}.npz")
    cs = o["mrmr_plus_coreset"].shape[1]
    res = {}
    for s in range(len(o["source"])):
        src, tgt = scores[o["source"][s]], scores[o["target"][s]]
        for key, reg in REGRESSORS.items():
            # float64, as the benchmark wrapper casts every matrix
            c, p, pt = ours_class(src, tgt, cs, s, reg)
            # float32, the original's input dtype (data_loader.py:34): isolates the selection algorithm
            c32, _, _ = ours_class(scores32[o["source"][s]], scores32[o["target"][s]], cs, s, reg)
            _, pf, _ = ours_class(src, tgt, cs, s, reg, fixed=o[f"{key}_coreset"][s])
            wc, wp = ours_wrapper(src, cs, reg, seed=s)
            items = [("coreset", c), ("coreset_f32", c32), ("pred_test", p), ("pred_train", pt), ("fixed_pred_test", pf),
                     ("wrapper_coreset", wc), ("wrapper_pred_train", wp)]
            for k, v in items:
                res.setdefault(f"{key}_{k}", []).append(v)
    res = {k: np.stack(v) for k, v in res.items()}
    # benchmark setting: one call on all models with metric = score, scored on each seed's target models (in-sample)
    _, est = ours_wrapper(scores, cs, "kernel_ridge")
    res["selfmetric_pred_all"] = est
    np.savez_compressed(WORK / f"ours_{name}.npz", **res)
    true = scores.mean(1)
    summary = {}
    for key in REGRESSORS:
        summary[f"{key}_mae"] = float(np.mean([np.abs(p - true[t]).mean() for p, t in zip(res[f"{key}_pred_test"], o["target"])]))
        summary[f"{key}_coreset_f32_equal"] = bool(np.array_equal(res[f"{key}_coreset_f32"], o[f"{key}_coreset"]))
    print(f"ours {name:14s} " + " ".join(f"{k}={v}" for k, v in summary.items()), flush=True)
    return name, summary


def run_synth():
    o = np.load(WORK / "orig_synth.npz")
    cs = o["mrmr_plus_coreset"].shape[1]
    res = {}
    for s in range(len(o["source"])):
        S = o["scores"][s].astype(np.float64)
        src, tgt = S[o["source"][s]], S[o["target"][s]]
        for key, reg in REGRESSORS.items():
            c, p, _ = ours_class(src, tgt, cs, s, reg, continuous_mi_k=8)
            _, pf, _ = ours_class(src, tgt, cs, s, reg, fixed=o[f"{key}_coreset"][s])
            res.setdefault(f"{key}_coreset", []).append(c)
            res.setdefault(f"{key}_pred_test", []).append(p)
            res.setdefault(f"{key}_fixed_pred_test", []).append(pf)
            print(f"ours synth seed={s} {key:10s} MAE={np.abs(p - tgt.mean(1)).mean():.4f}", flush=True)
    np.savez_compressed(WORK / "ours_synth.npz", **{k: np.stack(v) for k, v in res.items()})


if __name__ == "__main__":
    run_synth()
    datasets = list(json.loads((WORK / "orig.json").read_text())["datasets"])
    datasets.sort(key=lambda d: -(WORK / f"scores_{d}.npy").stat().st_size)
    with Pool(max(1, min(WORKERS, len(datasets)))) as pool:
        summaries = dict(pool.map(run_dataset, datasets, chunksize=1))
    write_json(WORK / "ours.json", {"datasets": summaries, "env": env_snapshot(HERE)})
