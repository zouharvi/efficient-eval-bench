import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))
from common import env_snapshot, write_json
from shared import BASE_SEED, RUNS, WORKERS, complexity

# noise: metric independent of the human scores (model-free, like the original's random item draws)
# oracle: metric = human score (informational upper bound of the metric-guided item choice)
VARIANTS = ["noise", "oracle"]


def one_run(y, xs, winners, variant, run_id):
    sys.path.insert(0, str(HERE.parent.parent))
    from efficient_eval_bench.methods import active_evaluation_budgets, model_estimate

    rng = np.random.default_rng(BASE_SEED + run_id)
    yp = y[:, rng.permutation(y.shape[1])]
    s = rng.normal(size=yp.shape) if variant == "noise" else yp
    models = [f"s{i}" for i in range(y.shape[0])]
    data = [{"scores": dict(zip(models, yp[:, t].tolist())), "scores_metrics": {m: {"metric": float(v)} for m, v in zip(models, s[:, t])}, "cost": 1.0}
            for t in range(yp.shape[1])]
    out = active_evaluation_budgets(data, [int(b) for b in xs], seed=run_id)
    acc, spent, exhausted = [], [], False
    for res in out:
        est = np.array([model_estimate(res[m]) for m in models])
        acc.append(int(np.argmax(est)) in winners)
        spent.append(sum(len(res[m]["items"]) for m in models))
        exhausted |= max(len(res[m]["items"]) for m in models) >= y.shape[1]
    return np.array(acc), np.array(spent), exhausted


orig = json.loads((WORK / "orig.json").read_text())
results, grids = {}, {}
for name, env in orig["envs"].items():
    y = np.load(WORK / "env" / f"{name}.npy")
    xs = np.array(env["grid"])
    for variant in VARIANTS:
        t0 = time.perf_counter()
        out = Parallel(n_jobs=WORKERS)(delayed(one_run)(y, xs, env["env_copeland_winners"], variant, r) for r in range(RUNS))
        acc = np.stack([o[0] for o in out])
        spent = np.stack([o[1] for o in out])
        grids[f"{name}/{variant}"] = acc
        results.setdefault(name, {})[variant] = {
            "grid_complexity": complexity(acc.mean(axis=0), xs),
            "final_accuracy": float(acc[:, -1].mean()),
            "max_overspend": int((spent - xs[None, :]).max()),
            "runs_exhausting_items": int(sum(o[2] for o in out)),
            "seconds": time.perf_counter() - t0,
        }
        r = results[name][variant]
        print(f"ours env  {name} {variant:6s} grid={r['grid_complexity']} final_acc={r['final_accuracy']:.3f} "
              f"overspend={r['max_overspend']} exhausted={r['runs_exhausting_items']} ({r['seconds']:.0f}s)", flush=True)

np.savez_compressed(WORK / "ours_grids.npz", **grids)
write_json(WORK / "ours.json", {"runs": RUNS, "results": results, "env": env_snapshot(HERE)})
