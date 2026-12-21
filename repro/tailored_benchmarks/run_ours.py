import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json

N_SET, N_GSET = 30, 10
WORKERS = int(os.environ.get("TB_WORKERS", os.cpu_count()))
# default: as the benchmark calls it (g_frac=0.5); g10: G-set of 10 as in the original;
# orig_sets: g10 with the original's G-set and per-target N-sets handed to our function (same run)
VARIANTS = {"default": {}, "g10": {"g_frac": N_GSET / N_SET}, "orig_sets": {"g_frac": N_GSET / N_SET}}


def to_data(S):
    models = [f"m{i}" for i in range(S.shape[0])]
    data = []
    for col in S.T.tolist():
        scores = dict(zip(models, col))
        data.append({"scores": scores, "scores_metrics": {m: {"metric": scores[m]} for m in models}, "cost": 1.0})
    return models, data


def run_one(job):
    ds, variant, seed, orig_run = job
    from efficient_eval_bench.methods import model_estimate
    import efficient_eval_bench.methods.tailored_benchmarks as tb
    d = np.load(WORK / f"{ds}.npz")
    S = np.vstack([d["src_gold"], d["tgt_gold"]])
    n_src = d["src_gold"].shape[0]
    models, data = to_data(S)
    real = tb._kmedoids
    if variant == "orig_sets":
        # our function calls _kmedoids once for the G-set, then once per model in data order
        targets = sorted(int(t) for t in orig_run["sources"])
        nsets = dict(zip(targets, orig_run["nsets"]))
        calls = iter(range(-1, len(models)))

        def patched(D, k, seed=0):
            i = next(calls)
            if i == -1:
                assert k == len(orig_run["gset"])
                return list(orig_run["gset"])
            if i in nsets:
                assert k == len(nsets[i])
                return list(nsets[i])
            return real(D, k, seed=seed)
        tb._kmedoids = patched
    t0 = time.perf_counter()
    try:
        out = tb.tailored_benchmarks_budgets(data, [N_SET * len(models)], seed=seed, **VARIANTS[variant])[0]
    finally:
        tb._kmedoids = real
    est = np.array([model_estimate(out[m]) for m in models[n_src:]])
    from scipy.stats import kendalltau
    mae = float(np.abs(est - d["true"]).mean())
    tau = float(kendalltau(d["true"], est).correlation)
    print(f"ours {ds} {variant:9s} seed={seed} mae={mae:.4f} tau={tau:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return {"dataset": ds, "variant": variant, "seed": seed, "estimates": est.tolist(), "mae": mae, "tau": tau,
            "seconds": time.perf_counter() - t0}


if __name__ == "__main__":
    orig = json.loads((WORK / "orig.json").read_text())
    runs = {(r["dataset"], r["run"]): r for r in orig["results"]}
    jobs = [(ds, v, r, runs[(ds, r)] if v == "orig_sets" else None)
            for ds in orig["datasets"] for v in VARIANTS for r in range(orig["runs"])]
    # hellaswag first: the largest jobs
    jobs.sort(key=lambda j: j[0] != "hellaswag")
    with get_context("spawn").Pool(min(WORKERS, len(jobs))) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    write_json(WORK / "ours.json", {"variants": VARIANTS, "results": results, "env": env_snapshot(HERE)})
