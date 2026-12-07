import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# paper §5.3, Figure 1 and Table (regression), arXiv:2605.11205
PAPER = {"min_rho_avg_biased": 0.242, "min_rho_avg_mcar": 0.770, "min_rho_irt_biased": 0.993,
         "gamma3_biased": 0.199, "r2_biased": 0.777, "gamma3_mcar": 0.063, "r2_mcar": 0.878, "power_r2": 0.587}
RHO_TOL, R2_TOL, REL_TOL = 0.02, 0.03, 0.05
MATCH_TOL = 0.005

orig_meta = json.loads((WORK / "orig.json").read_text())
orig = np.load(WORK / "orig.npz")
ours = np.load(WORK / "ours.npz")
summ = orig_meta["summary"]
reg = orig_meta["regression"]
cells = np.array(orig_meta["cells"])
fit = cells[:, 0] > 0
n_seeds = orig_meta["n_seeds"]

got = {
    "min_rho_avg_biased": min(r["rho_avg_biased_mean"] for r in summ),
    "min_rho_avg_mcar": min(r["rho_avg_mcar_mean"] for r in summ),
    "min_rho_irt_biased": min(r["rho_irt_biased_mean"] for r in summ),
    "gamma3_biased": reg["biased"]["gamma"][3], "r2_biased": reg["biased"]["r2"],
    "gamma3_mcar": reg["mcar"]["gamma"][3], "r2_mcar": reg["mcar"]["r2"],
    "power_r2": orig_meta["power_r2"],
}
se3 = {"gamma3_biased": reg["biased"]["se"][3], "gamma3_mcar": reg["mcar"]["se"][3]}
env = {}
for k, p in PAPER.items():
    if k.startswith("gamma3"):
        tol = max(REL_TOL * abs(p), 2 * se3[k])
    elif "r2" in k:
        tol = R2_TOL
    else:
        tol = RHO_TOL
    env[k] = {"paper": p, "orig": got[k], "tol": tol, "ok": abs(got[k] - p) <= tol}
env_ok = all(v["ok"] for v in env.values())


def compare(a, b, paired):
    # grid mean over the cells where IRT is fitted, one value per seed
    ma, mb = a[fit].mean(0), b[fit].mean(0)
    if paired:
        se = float(np.std(ma - mb, ddof=1) / np.sqrt(n_seeds)) if n_seeds > 1 else 0.0
    else:
        se = float(np.sqrt(np.var(ma, ddof=1) / n_seeds + np.var(mb, ddof=1) / n_seeds)) if n_seeds > 1 else 0.0
    diff = float(ma.mean() - mb.mean())
    tol = max(MATCH_TOL, 2 * se)
    return {"ours": float(ma.mean()), "orig": float(mb.mean()), "diff": diff, "se": se, "tol": tol, "ok": abs(diff) <= tol,
            "ours_min_cell": float(a.mean(1).min()), "orig_min_cell": float(b.mean(1).min()),
            "max_abs_cell_diff": float(np.abs(a.mean(1) - b.mean(1)).max())}


match = {
    # same mask and responses: our 1PL estimator vs the original 2PL fit
    "component_biased": compare(ours["patched_biased"], orig["rho_irt_biased"], True),
    "component_mcar": compare(ours["patched_mcar"], orig["rho_irt_mcar"], True),
    # our own random acquisition vs the original's IRT under MCAR with the same number of observations
    "method": compare(ours["native"], orig["rho_irt_mcar"], False),
}
match_component, match_method = match["component_biased"]["ok"], match["method"]["ok"]
if not env_ok:
    status = "blocked"
elif match_component and match_method:
    status = "reproduced"
elif match_component or match_method:
    status = "partial"
else:
    status = "mismatch"
smoke = orig_meta["smoke"]

S_vals = sorted(set(cells[:, 0]))
by_s = []
for S in S_vals:
    sel = cells[:, 0] == S
    row = {"S": S}
    for name, a in [("orig avg biased", orig["rho_avg_biased"]), ("orig IRT biased", orig["rho_irt_biased"]),
                    ("ours biased mask", ours["patched_biased"]), ("orig avg MCAR", orig["rho_avg_mcar"]),
                    ("orig IRT MCAR", orig["rho_irt_mcar"]), ("ours MCAR mask", ours["patched_mcar"]), ("ours native", ours["native"])]:
        row[name] = float(a[sel].mean())
    by_s.append(row)

write_json(HERE / "result.json", {
    "method": "scaling_law_eval_failure", "status": status, "smoke": smoke, "n_seeds": n_seeds,
    "env_ok": env_ok, "env": env, "committed_max_abs_diff": orig_meta["committed_max_abs_diff"],
    "match_component": match_component, "match_method": match_method, "match": match, "by_sparsity": by_s,
})

lines = [
    f"# Scaling Law IRT Recovery: {status}" + (" (SMOKE, 2 seeds: not a result)" if smoke else ""),
    "",
    f"env_ok={env_ok}: original grid sweep vs paper §5.3 (rho tol {RHO_TOL}, R² tol {R2_TOL}, gamma3 tol max({REL_TOL:.0%}, 2se)). "
    f"Max |transcribed - committed grid_summary.csv|: " + ", ".join(f"{k} {v:.4f}" for k, v in orig_meta["committed_max_abs_diff"].items()),
    "",
    "| quantity | paper | orig | tol | ok |",
    "|---|---|---|---|---|",
]
lines += [f"| {k} | {v['paper']:.3f} | {v['orig']:.4f} | {v['tol']:.3f} | {v['ok']} |" for k, v in env.items()]
lines += [
    "",
    f"match_component (same biased mask, ours 1PL vs orig 2PL, paired) = {match_component}; match_method (own random acquisition vs orig IRT on MCAR mask) = {match_method}.",
    "Spearman rho with the true abilities, mean over the 140 cells with S > 0, tol max(0.005, 2 SE over seeds).",
    "",
    "| comparison | ours | orig | diff (tol) | ours min cell | orig min cell | max abs cell diff | ok |",
    "|---|---|---|---|---|---|---|---|",
]
lines += [f"| {k} | {v['ours']:.4f} | {v['orig']:.4f} | {v['diff']:+.4f} ({v['tol']:.4f}) | {v['ours_min_cell']:.4f} | {v['orig_min_cell']:.4f} | {v['max_abs_cell_diff']:.4f} | {v['ok']} |"
          for k, v in match.items()]
cols = [k for k in by_s[0] if k != "S"]
lines += ["", "Mean rho by sparsity (over D and seeds):", "", "| S | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
lines += [f"| {r['S']:.2f} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |" for r in by_s]
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
