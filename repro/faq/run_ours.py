import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
from efficient_eval_bench.methods import model_estimate
from efficient_eval_bench.methods.faq import faq_budgets

cfg = json.loads((WORK / "config.json").read_text())
DATASETS = ["mmlu-pro", "bbh+gpqa+ifeval+math+musr"]


def build(ds):
    z = np.load(WORK / f"{ds}.npz")
    items = z["items"]
    H = z["M1"][z["hist"]][:, items]
    T = z["M2"][z["test"]][:, items]
    # historical models: metric = their true labels; new models have no proxy, so their metric is the
    # historical item mean, which makes their columns vanish after our item-mean centering (faq.py:35-36)
    prior = H.mean(axis=0)
    hist = [f"h{i}" for i in range(len(H))]
    new = [f"t{i}" for i in range(len(T))]
    data = []
    for j in range(len(items)):
        scores = {**dict(zip(hist, H[:, j].tolist())), **dict(zip(new, T[:, j].tolist()))}
        metric = {**{m: {"metric": scores[m]} for m in hist}, **{m: {"metric": float(prior[j])} for m in new}}
        data.append({"scores": scores, "scores_metrics": metric, "cost": 1.0})
    return data, new, T.mean(axis=1), len(hist) + len(new)


def job(args):
    ds, seed = args
    data, new, mu, n_models = build(ds)
    n_q = len(data)
    n_bs = [int(n_q * bp) for bp in cfg["budget_props"]]
    t0 = time.perf_counter()
    outs = faq_budgets(data, [nb * n_models for nb in n_bs], seed=seed)
    sec = time.perf_counter() - t0
    res = {}
    for bp, nb, out in zip(cfg["budget_props"], n_bs, outs):
        est = np.array([model_estimate(out[m]) for m in new])
        assert all(len(out[m]["items"]) == nb for m in new)
        res[str(bp)] = {"theta": est.tolist(), "rmse": float(np.sqrt(np.mean((est - mu) ** 2)))}
    print(f"ours {ds} seed={seed}: " + " ".join(f"b={bp} rmse={r['rmse']:.5f}" for bp, r in res.items()) + f" ({sec:.0f}s)", flush=True)
    return ds, seed, res, sec


if __name__ == "__main__":
    jobs = [(ds, s) for ds in DATASETS for s in cfg["seeds"]]
    workers = int(os.environ.get("FAQ_WORKERS", "8"))
    results = {ds: {} for ds in DATASETS}
    with ProcessPoolExecutor(workers) as ex:
        for ds, seed, res, sec in ex.map(job, jobs):
            results[ds][str(seed)] = {"budgets": res, "seconds": sec}

    write_json(WORK / "ours.json", {"results": results, "env": env_snapshot(HERE)})
