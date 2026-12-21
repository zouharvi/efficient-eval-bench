import ast
import importlib.metadata
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.stats

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
ORIG = HERE / "orig" / "subset2evaluate"
# appended, not inserted: repro/subset2evaluate/ (this dir) must not shadow the installed package
sys.path.append(str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json

import subset2evaluate.evaluate
import subset2evaluate.methods
import subset2evaluate.select_subset

assert subset2evaluate.__file__ and not Path(subset2evaluate.__file__).resolve().is_relative_to(HERE.resolve()), subset2evaluate.__file__
from efficient_eval_bench.methods import METHODS_BUDGETS, model_estimate
from efficient_eval_bench.utils import meta_evaluate_scores_subset

NAMES = {"metric_var": "Metric Variance", "metric_avg": "Metric Average (difficulty)", "metric_cons": "Metric Consistency"}

orig = json.loads((WORK / "orig.json").read_text())
orig_data = json.loads((WORK / "orig_data.json").read_text())


def fn_ast(path, name):
    for node in ast.walk(ast.parse(Path(path).read_text())):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.dump(node)
    return None


# our wrapper calls the installed PyPI package, not orig/: check the functions it uses are the same code
installed = {"methods.py": subset2evaluate.methods.__file__, "select_subset.py": subset2evaluate.select_subset.__file__, "evaluate.py": subset2evaluate.evaluate.__file__}
same_code = {}
for fname, fn in [("methods.py", "metric_avg"), ("methods.py", "metric_var"), ("methods.py", "metric_consistency"), ("select_subset.py", "basic"), ("evaluate.py", "get_model_absolute")]:
    a, b = fn_ast(installed[fname], fn), fn_ast(ORIG / fname, fn)
    same_code[f"{fname}:{fn}"] = a is not None and a == b


def to_ours(mats):
    models = mats["models"]
    data = []
    for h, mt in zip(mats["human"], mats["metric"]):
        data.append({
            "scores": dict(zip(models, h)),
            "scores_metrics": {m: {"metric": v} for m, v in zip(models, mt)},
            "cost": 1.0,
        })
    return data


def spearman(est, true):
    with warnings.catch_warnings(category=scipy.stats.ConstantInputWarning, action="error"):
        try:
            return float(scipy.stats.spearmanr(true, est).correlation)
        except scipy.stats.ConstantInputWarning:
            return 0.0


def run(data, budgets):
    models = list(data[0]["scores"].keys())
    full = {m: [x["scores"][m] for x in data] for m in models}
    true = [float(np.mean(full[m])) for m in models]
    out = {}
    for method, name in NAMES.items():
        t0 = time.perf_counter()
        # seed is passed like scripts/01-run_all.py does
        res = METHODS_BUDGETS[name](data, budgets, seed=0)
        rows = []
        for budget, r in zip(budgets, res):
            est = {m: model_estimate(r[m]) for m in models}
            meta = meta_evaluate_scores_subset(r, full)
            rows.append({
                "budget": budget,
                "items": sorted(r[models[0]]["items"]),
                "same_items_all_models": all(sorted(r[m]["items"]) == sorted(r[models[0]]["items"]) for m in models),
                "spearman": spearman([est[m] for m in models], true),
                "kendall": float(meta["corr_tau"]),
                "mae": float(meta["mae_model"]),
                "means": est,
            })
        out[method] = {"rows": rows, "seconds": time.perf_counter() - t0}
    return out


wmt = {}
for name in orig["loaded"]:
    mats = orig_data["wmt"][name]
    data = to_ours(mats)
    n_models = len(mats["models"])
    # README protocol: top int(N * prop) items, expressed as our budget in item x model evaluations
    budgets = [int(len(data) * p) * n_models for p in orig["props_readme"]]
    wmt[name] = run(data, budgets)
    print(f"ours {name:18s} " + " ".join(f"{m}={np.mean([r['spearman'] for r in v['rows']]):.4f}" for m, v in wmt[name].items()), flush=True)

synth = {}
for key, mats in orig_data["synth"].items():
    data = to_ours(mats)
    # budgets exactly as scripts/01-run_all.py builds them
    budgets = [int(b * len(data) * len(data[0]["scores"])) for b in orig["budgets_frac"]]
    synth[key] = run(data, budgets)
    print(f"ours synth {key} done", flush=True)

write_json(WORK / "ours.json", {
    "wmt": wmt, "synth": synth, "same_code": same_code,
    "installed_subset2evaluate": {"version": importlib.metadata.version("subset2evaluate"), "file": subset2evaluate.__file__},
    "env": env_snapshot(HERE),
})
