import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# printed MAE in orig/tutorials/anchor_points.ipynb (clustering="irt", random_state=42, 100 anchors)
NOTEBOOK_MAE = {"harness_truthfulqa_mc_0": 0.016, "gsm8k": 0.019, "winogrande": 0.024, "arc": 0.023, "hellaswag": 0.020, "mmlu": 0.028}
# notebook values are rounded to 3 decimals; leave room for sklearn/numpy version drift
ENV_TOL = 0.003
TOL = 0.005

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
seeds = list(ours["results"].keys())


def stats(vals):
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals))}


rows = {}
for scenario, target in NOTEBOOK_MAE.items():
    o_irt = orig["results"]["irt"]["42"][scenario]["mae_weighted"]
    o_cor_w = stats([orig["results"]["correct."][s][scenario]["mae_weighted"] for s in seeds])
    o_cor_unw = stats([orig["results"]["correct."][s][scenario]["mae_unweighted"] for s in seeds])
    helpers = stats([ours["results"][s][scenario]["helpers_unweighted"] for s in seeds])
    helpers_w = stats([ours["results"][s][scenario]["helpers_weighted"] for s in seeds])
    full_all = stats([ours["results"][s][scenario]["full_all_models"] for s in seeds])
    full_test = stats([ours["results"][s][scenario]["full_test_models"] for s in seeds])
    a_orig = set(orig["results"]["correct."]["42"][scenario]["anchors"])
    a_ours = set(ours["results"]["42"][scenario]["helpers_anchors"])
    tol = max(TOL, 2 * o_cor_w["sd"])
    rows[scenario] = {
        "notebook_irt": target,
        "orig_irt_seed42": o_irt,
        "env_ok": abs(o_irt - target) <= ENV_TOL,
        "orig_correct_weighted": o_cor_w,
        "orig_correct_unweighted": o_cor_unw,
        "ours_helpers_unweighted": helpers,
        "ours_helpers_weighted": helpers_w,
        "ours_full_all_models": full_all,
        "ours_full_test_models": full_test,
        "anchor_jaccard_seed42": len(a_orig & a_ours) / len(a_orig | a_ours),
        "tol": tol,
        "match_clustering": abs(helpers["mean"] - o_cor_unw["mean"]) <= tol,
        # same protocol (train/test split) and same estimator; full_* differ in protocol and are informational
        "match_method": abs(helpers_w["mean"] - o_cor_w["mean"]) <= tol,
    }

env_ok = all(r["env_ok"] for r in rows.values())
match = all(r["match_method"] for r in rows.values())
status = "blocked" if not env_ok else ("reproduced" if match else "mismatch")
write_json(HERE / "result.json", {"method": "tiny_benchmarks", "status": status, "env_ok": env_ok, "rows": rows, "irt": ours["irt"]})

fmt = lambda d: f"{d['mean']:.4f}±{d['sd']:.4f}"
lines = [
    f"# tinyBenchmarks: {status}",
    "",
    f"env_ok={env_ok} (original pipeline reproduces notebook MAE within {ENV_TOL})",
    "",
    "| scenario | notebook (irt) | orig irt | orig correct. weighted | orig correct. unweighted | ours helpers | ours helpers weighted | ours full (all models) | ours full (test models) | anchor jaccard |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for s, r in rows.items():
    lines.append(
        f"| {s} | {r['notebook_irt']:.3f} | {r['orig_irt_seed42']:.4f} | {fmt(r['orig_correct_weighted'])} | {fmt(r['orig_correct_unweighted'])} | "
        f"{fmt(r['ours_helpers_unweighted'])} | {fmt(r['ours_helpers_weighted'])} | {fmt(r['ours_full_all_models'])} | {fmt(r['ours_full_test_models'])} | {r['anchor_jaccard_seed42']:.2f} |"
    )
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
