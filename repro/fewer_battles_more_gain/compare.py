import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# orig/README.md results table: AUC averaged over the 4 checkpoints, 5 seeds and the other two factors
README = {
    "A-optim": {"Chatbot": 0.8880, "PPE": 0.8033, "Real": 0.8494, "Simu": 0.8418, "ELO": 0.8406, "m-ELO": 0.8506, "Total": 0.8456},
    "Random": {"Chatbot": 0.8797, "PPE": 0.8021, "Real": 0.8501, "Simu": 0.8316, "ELO": 0.8379, "m-ELO": 0.8439, "Total": 0.8409},
}
COLUMNS = {
    "Chatbot": lambda r: r["ds"] == "Chatbot", "PPE": lambda r: r["ds"] == "PPE",
    "Real": lambda r: not r["simu"], "Simu": lambda r: r["simu"],
    "ELO": lambda r: r["method"] == "ELO", "m-ELO": lambda r: r["method"] == "m-ELO", "Total": lambda r: True,
}
# different machine, torch and numpy than the README run
ENV_TOL = 0.02
TOL = 0.01

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
seeds = orig["seeds"]
env_runs = [r for r in orig["runs"] if r["part"] == "env"]


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
    return float(d.mean()), se


env_rows = {}
for sel, cols in README.items():
    for col, paper in cols.items():
        per_seed = [np.mean([np.mean(r["aucs"]) for r in env_runs if r["select"] == sel and r["seed"] == s and COLUMNS[col](r)] or [np.nan]) for s in seeds]
        per_seed = [v for v in per_seed if not np.isnan(v)]
        if not per_seed:
            continue
        m, sd = float(np.mean(per_seed)), float(np.std(per_seed))
        tol = max(ENV_TOL, 2 * sd)
        env_rows[f"{sel}/{col}"] = {"paper": paper, "orig": m, "sd": sd, "tol": tol, "ok": abs(m - paper) <= tol}
env_ok = all(r["ok"] for r in env_rows.values())

item_runs = {(r["ds"], r["select"], r["seed"]): r for r in orig["runs"] if r["part"] == "items"}
method_rows = {}
for o in ours["method"]:
    method_rows.setdefault(o["ds"], []).append(o)
method = {}
for ds, rows in method_rows.items():
    o_a = [item_runs[(ds, "A-optim", r["seed"])]["aucs"] for r in rows]
    o_r = [item_runs[(ds, "Random", r["seed"])]["aucs"] for r in rows]
    u = [r["aucs"] for r in rows]
    d, se = paired(np.mean(u, axis=1), np.mean(o_a, axis=1))
    tol = max(TOL, 2 * se)
    method[ds] = {
        "orig_aoptim": np.mean(o_a, axis=0).tolist(), "orig_random": np.mean(o_r, axis=0).tolist(), "ours": np.mean(u, axis=0).tolist(),
        "items_touched": np.mean([r["items_touched"] for r in rows], axis=0).tolist(),
        "diff": d, "se": se, "tol": tol, "match": abs(d) <= tol, "not_worse": d >= -tol,
    }
match_method = all(v["match"] for v in method.values())

est = ours["estimator"]
est_groups = {}
for e in est:
    est_groups.setdefault(f"{e['part']}/{e['ds']}/{'simu' if e['simu'] else 'real'}/{e['select']}", []).append(e)
estimator = {}
for k, es in est_groups.items():
    d, se = paired([np.mean(e["ours_bt"]) for e in es], [np.mean(e["orig"]) for e in es])
    estimator[k] = {"orig": float(np.mean([e["orig"] for e in es])), "ours_bt": float(np.mean([e["ours_bt"] for e in es])), "diff": d, "se": se}
d_all, se_all = paired([np.mean(e["ours_bt"]) for e in est], [np.mean(e["orig"]) for e in est])
match_estimator = abs(d_all) <= max(TOL, 2 * se_all)

sel_keys = ["orig_recomputed", "ours_diag", "exact_ridge"]
selection = {k: float(np.mean([s[k] for s in ours["selection"]])) for k in sel_keys} if ours["selection"] else {}

if not env_ok:
    status = "blocked"
elif match_method and match_estimator:
    status = "reproduced"
elif match_method or match_estimator:
    status = "partial"
else:
    status = "mismatch"

write_json(HERE / "result.json", {
    "method": "fewer_battles_more_gain", "status": status, "smoke": orig["smoke"], "env_ok": env_ok, "match_method": match_method,
    "match_estimator": match_estimator, "estimator_diff": d_all, "estimator_se": se_all,
    "env": env_rows, "method_rows": method, "estimator": estimator, "selection_agreement": selection,
    "selection_runs": ours["selection"], "checkpoints": ours["checkpoints"],
})

f = lambda xs: "/".join(f"{x:.3f}" for x in xs)
lines = [
    f"# Fewer Battles, More Gain (Adaptive-Arena): {status}" + (" (SMOKE)" if orig["smoke"] else ""),
    "",
    f"env_ok={env_ok}: original main.py vs orig/README.md table (AUC = pairwise ranking accuracy vs m-ELO ground truth), tol max({ENV_TOL}, 2sd over seeds).",
    "",
    "| row/column | README | orig | tol | ok |",
    "|---|---|---|---|---|",
]
lines += [f"| {k} | {r['paper']:.4f} | {r['orig']:.4f}±{r['sd']:.4f} | {r['tol']:.3f} | {r['ok']} |" for k, r in env_rows.items()]
lines += [
    "",
    f"match_method={match_method}: same BT-consistent item-level data, equal generation cost (2 per battle); AUC at {ours['checkpoints']} battles = budgets {[2 * c for c in ours['checkpoints']]}.",
    "",
    "| dataset | orig A-optim | orig Random | ours | items ours touched | diff (tol) | match | not worse |",
    "|---|---|---|---|---|---|---|---|",
]
lines += [f"| {ds} | {f(v['orig_aoptim'])} | {f(v['orig_random'])} | {f(v['ours'])} | {f(v['items_touched'])} | {v['diff']:+.4f} ({v['tol']:.4f}) | {v['match']} | {v['not_worse']} |" for ds, v in method.items()]
lines += [
    "",
    f"match_estimator={match_estimator}: ours _bradley_terry on the original's own battles vs the original's m-ELO, AUC averaged over checkpoints; overall diff {d_all:+.4f}±{se_all:.4f}.",
    "",
    "| runs | orig m-ELO | ours BT | diff±se |",
    "|---|---|---|---|",
]
lines += [f"| {k} | {v['orig']:.4f} | {v['ours_bt']:.4f} | {v['diff']:+.4f}±{v['se']:.4f} |" for k, v in estimator.items()]
if selection:
    lines += [
        "",
        "Selection criterion, fraction of the original A-optim steps (simulation runs) where the criterion picks the original's pair, same state:",
        "",
        "| recomputed original (sanity) | ours, diagonal C | exact A-opt, ridge lambda=1 |",
        "|---|---|---|",
        f"| {selection['orig_recomputed']:.3f} | {selection['ours_diag']:.3f} | {selection['exact_ridge']:.3f} |",
    ]
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
