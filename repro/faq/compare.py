import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
LOGS = HERE / "orig" / "logs" / "final"
sys.path.insert(0, str(HERE.parent))
from common import write_json

ENV_REL_TOL, ENV_COV_TOL = 0.05, 0.02
MATCH_TOL = 0.0005

cfg = json.loads((WORK / "config.json").read_text())
orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
summary = pd.read_csv(LOGS / "cleaned" / "faq_summary.csv").query("mcar_obs_prob == 1.0")
per_seed = pd.read_csv(LOGS / "faq_final_logs.csv").query("mcar_obs_prob == 1.0")


def ms(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}


rows = []
for ds, o in orig["datasets"].items():
    mu_all = np.array(o["mu"])
    ti = np.array(o["test_in_rows"])
    full_rows = len(o["rows"]) > len(ti)
    for bp, r in o["budgets"].items():
        faq, unif = r["faq"], r["unif"]
        ess = ms([(u["mean_width"] / f["mean_width"]) ** 2 for u, f in zip(unif, faq)])
        cov = ms([f["coverage"] for f in faq])
        rel = summary.query(f"dataset == '{ds}' and prop_budget == {bp}")
        rel_ess = float(rel.ess_multiplier.iloc[0]) if len(rel) else None
        rel_cov = float(rel.coverage.iloc[0]) if len(rel) else None
        ps = per_seed.query(f"dataset == '{ds}' and prop_budget == {bp}").set_index("seed").mean_width
        width_rel_diff = max(abs(f["mean_width"] / ps[f["seed"]] - 1) for f in faq) if len(ps) else None
        env_tol = max(ENV_REL_TOL * rel_ess, 2 * ess["sd"]) if rel_ess else None
        env_ok = None if cfg["smoke"] or rel_ess is None else bool(abs(ess["mean"] - rel_ess) <= env_tol and abs(cov["mean"] - rel_cov) <= ENV_COV_TOL)

        mu = mu_all[ti]
        rmse = lambda th: float(np.sqrt(np.mean((np.asarray(th)[ti] - mu) ** 2)))
        o_rmse = [rmse(f["theta"]) for f in faq]
        u_rmse = [rmse(u["theta"]) for u in unif]
        our_rmse = [ours["results"][ds][str(f["seed"])]["budgets"][bp]["rmse"] for f in faq]
        o_s, u_s, w_s = ms(o_rmse), ms(u_rmse), ms(our_rmse)
        se = np.sqrt(o_s["sd"] ** 2 / o_s["n"] + w_s["sd"] ** 2 / w_s["n"])
        tol = max(MATCH_TOL, 2 * se)
        diff = w_s["mean"] - o_s["mean"]
        # paired over seeds: same seed index, different RNG streams on the two sides
        o_th = np.array([np.asarray(f["theta"])[ti] for f in faq])
        w_th = np.array([ours["results"][ds][str(f["seed"])]["budgets"][bp]["theta"] for f in faq])
        rows.append({
            "dataset": ds, "prop_budget": float(bp), "N_B": r["N_B"], "hparams": r["hparams"],
            "orig_ess": ess, "released_ess": rel_ess, "orig_coverage": cov, "released_coverage": rel_cov,
            "orig_vs_released_width_max_rel_diff": width_rel_diff, "env_on_all_new_models": full_rows,
            "env_tol": env_tol, "env_ok": env_ok,
            "orig_rmse": o_s, "unif_rmse": u_s, "ours_rmse": w_s,
            "orig_ess_mse": (u_s["mean"] / o_s["mean"]) ** 2, "ours_ess_mse": (u_s["mean"] / w_s["mean"]) ** 2,
            "ours_minus_orig_rmse": diff, "tol": tol, "match_method": bool(abs(diff) <= tol),
            "corr_ours_orig_estimates": float(np.corrcoef(o_th.mean(axis=0), w_th.mean(axis=0))[0, 1]),
        })

envs = [r["env_ok"] for r in rows]
env_ok = None if cfg["smoke"] else all(envs)
matches = [r["match_method"] for r in rows]
if cfg["smoke"]:
    status = "smoke"
elif not env_ok:
    status = "blocked"
else:
    status = "reproduced" if all(matches) else ("partial" if any(matches) else "mismatch")
write_json(HERE / "result.json", {"method": "faq", "status": status, "env_ok": env_ok, "config": cfg, "orig_device": orig["device"], "rows": rows})

f = lambda d: f"{d['mean']:.4f}±{d['sd']:.4f}"
lines = [
    f"# FAQ: {status}",
    "",
    f"env_ok={env_ok}: original faq_final.py + baselines_all.py (uniform) on the fully observed setting reproduce the released ESS multiplier"
    f" (faq_summary.csv) within max({ENV_REL_TOL:.0%}, 2sd) and coverage within {ENV_COV_TOL}. Seeds {cfg['seeds'][0]}..{cfg['seeds'][-1]}, device {orig['device']}.",
    f"match_method: RMSE of the accuracy estimate on the same {cfg['n_test']} new models, ours vs orig, within max({MATCH_TOL}, 2SE). ESS(mse) = (RMSE uniform / RMSE method)^2.",
    "",
    "| dataset | budget | released ESS / cov | orig ESS / cov | env_ok | orig RMSE | ours RMSE | match | uniform RMSE | ESS(mse) orig / ours | corr est. |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for r in rows:
    rel = f"{r['released_ess']:.3f} / {r['released_coverage']:.3f}" if r["released_ess"] else "-"
    lines.append(
        f"| {r['dataset']} | {r['prop_budget']} | {rel} | {f(r['orig_ess'])} / {r['orig_coverage']['mean']:.3f} | {r['env_ok']} | "
        f"{f(r['orig_rmse'])} | {f(r['ours_rmse'])} | {r['match_method']} ({r['ours_minus_orig_rmse']:+.4f}, tol {r['tol']:.4f}) | "
        f"{f(r['unif_rmse'])} | {r['orig_ess_mse']:.2f} / {r['ours_ess_mse']:.2f} | {r['corr_ours_orig_estimates']:.3f} |"
    )
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
