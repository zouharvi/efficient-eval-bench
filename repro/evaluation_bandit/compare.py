import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# arXiv 2608.03437v2, Table 3 (App. C.4), "Homos." column, mean estimator; average tau_w over 20 budgets and 100 seeds
PAPER_HOMO = {"uniform": 0.937, "uniform_nonsquare": 0.933, "weighted_sampling_rank": 0.977, "ucb_c100sqrt2": 0.935}
# 3-decimal rounding plus seed variance (we run fewer seeds on homo100)
ENV_FLOOR = 0.005
WTAU_FLOOR = 0.003
MAE_FLOOR = 0.002
# our registered methods; ucb_c100sqrt2 is the original's code default, not ours, so it is informational
REGISTERED = {"uniform": "Random (uniform)", "uniform_nonsquare": "Random (nonsquare)", "weighted_sampling_rank": "Weighted Sampling", "ucb_csqrt2": "UCB"}
ALLOC_FRAC = 0.3

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
budget_fracs = np.linspace(0.1, 1.0, 20)
b_idx = int(np.argmin(np.abs(budget_fracs - ALLOC_FRAC)))


def mean_se(vals):
    vals = np.asarray(vals, dtype=float)
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0


def top_shares(counts, true_means):
    order = np.argsort(-true_means)
    c = np.asarray(counts, dtype=float)[order]
    return c[0] / c.sum(), c[:3].sum() / c.sum()


env = {}
for cfg in ["homo100", "homo50"]:
    rows = {}
    for name, target in PAPER_HOMO.items():
        m, se = mean_se([np.mean(r["wtau"]) for r in orig["runs"][cfg][name].values()])
        tol = max(ENV_FLOOR, 2 * se)
        rows[name] = {"paper": target, "orig": m, "orig_se": se, "tol": tol, "ok": abs(m - target) <= tol}
    m, se = mean_se([np.mean(r["wtau"]) for r in orig["runs"][cfg]["ucb_csqrt2"].values()])
    rows["ucb_csqrt2_vs_paper_ucb"] = {"paper": PAPER_HOMO["ucb_c100sqrt2"], "orig": m, "orig_se": se, "informational": True}
    env[cfg] = {"rows": rows, "ok": all(r["ok"] for k, r in rows.items() if "ok" in r)}
env_ok = any(e["ok"] for e in env.values())
env_config = next((cfg for cfg, e in env.items() if e["ok"]), None)

comparisons = {}
for cfg, c in orig["configs"].items():
    Y = np.load(WORK / f"data_{cfg}.npz")["Y"]
    for name in orig["methods"]:
        o_runs, u_runs = orig["runs"][cfg][name], ours["runs"].get(cfg, {}).get(name, {})
        seeds = [s for s in o_runs if s in u_runs]
        if not seeds:
            continue
        d_wtau, d_mae, exact, l1, shares_o, shares_u = [], [], [], [], [], []
        o_auc, u_auc, o_mae, u_mae, o_tau, u_tau, u_bench_wtau, u_bench_mae = [], [], [], [], [], [], [], []
        n_out_mismatch = 0
        for s in seeds:
            o, u = o_runs[s], u_runs[s]
            k = min(o["n_outputs"], u["n_outputs"])
            n_out_mismatch += o["n_outputs"] != u["n_outputs"]
            o_auc.append(np.mean(o["wtau"][:k]))
            u_auc.append(np.mean(u["wtau"][:k]))
            o_mae.append(np.mean(o["mae"][:k]))
            u_mae.append(np.mean(u["mae"][:k]))
            o_tau.append(np.mean(o["tau"][:k]))
            u_tau.append(np.mean(u["tau"][:k]))
            u_bench_wtau.append(np.mean(u["bench_corr_wtau"][:k]))
            u_bench_mae.append(np.mean(u["bench_mae_model"][:k]))
            d_wtau.append(u_auc[-1] - o_auc[-1])
            d_mae.append(u_mae[-1] - o_mae[-1])
            for co, cu in zip(o["counts"][:k], u["counts"][:k]):
                exact.append(co == cu)
                l1.append(np.abs(np.subtract(cu, co)).sum() / np.sum(co))
            true_means = Y[c["seeds"].index(int(s))].mean(axis=0)
            if k > b_idx:
                shares_o.append(top_shares(o["counts"][b_idx], true_means))
                shares_u.append(top_shares(u["counts"][b_idx], true_means))
        dw, dw_se = mean_se(d_wtau)
        dm, dm_se = mean_se(d_mae)
        tol_w, tol_m = max(WTAU_FLOOR, 2 * dw_se), max(MAE_FLOOR, 2 * dm_se)
        so = np.mean(shares_o, axis=0) if shares_o else [np.nan, np.nan]
        su = np.mean(shares_u, axis=0) if shares_u else [np.nan, np.nan]
        comparisons.setdefault(cfg, {})[name] = {
            "n_seeds": len(seeds),
            "orig_wtau_auc": mean_se(o_auc),
            "ours_wtau_auc": mean_se(u_auc),
            "diff_wtau": dw, "diff_wtau_se": dw_se, "tol_wtau": tol_w, "match_wtau": abs(dw) <= tol_w,
            "orig_mae_auc": mean_se(o_mae),
            "ours_mae_auc": mean_se(u_mae),
            "diff_mae": dm, "diff_mae_se": dm_se, "tol_mae": tol_m, "match_mae": abs(dm) <= tol_m,
            "orig_tau_auc": mean_se(o_tau)[0],
            "ours_tau_auc": mean_se(u_tau)[0],
            "ours_bench_corr_wtau_auc": float(np.mean(u_bench_wtau)),
            "ours_bench_mae_model_auc": float(np.mean(u_bench_mae)),
            "counts_exact_frac": float(np.mean(exact)),
            "counts_rel_l1": float(np.mean(l1)),
            f"orig_top1_top3_share_at_{ALLOC_FRAC}": [float(x) for x in so],
            f"ours_top1_top3_share_at_{ALLOC_FRAC}": [float(x) for x in su],
            "n_outputs_mismatch": int(n_out_mismatch),
            "registered_as": REGISTERED.get(name),
        }

match_method = {}
for name in REGISTERED:
    rows = [comparisons[cfg][name] for cfg in comparisons if name in comparisons[cfg]]
    match_method[name] = bool(rows) and all(r["match_wtau"] and r["match_mae"] for r in rows)
n_match = sum(match_method.values())
if not env_ok:
    status = "blocked"
elif n_match == len(match_method):
    status = "reproduced"
elif n_match > 0:
    status = "partial"
else:
    status = "mismatch"
same_package = orig["algorithms_sha256"] == ours["algorithms_sha256"]

write_json(HERE / "result.json", {
    "method": "evaluation_bandit",
    "status": status,
    "env_ok": env_ok,
    "env_config": env_config,
    "env": env,
    "match_method": match_method,
    "installed_package_equals_orig": same_package,
    "installed_package_file": ours["evaluation_bandit_file"],
    "comparisons": comparisons,
})

f3 = lambda x: f"{x[0]:.4f}±{x[1]:.4f}"
lines = [
    f"# evaluation_bandit: {status}",
    "",
    f"env_ok={env_ok} (config {env_config}); installed evaluation_bandit equals orig commit: {same_package}",
    "",
    "## env: original code vs paper Table 3 (Homos., mean estimator)",
    "",
    "| config | method | paper | orig | tol | ok |",
    "|---|---|---|---|---|---|",
]
for cfg, e in env.items():
    for name, r in e["rows"].items():
        lines.append(f"| {cfg} | {name} | {r['paper']:.3f} | {r['orig']:.4f}±{r['orig_se']:.4f} | {r.get('tol', float('nan')):.4f} | {r.get('ok', 'info')} |")
lines += [
    "",
    "## ours vs original, same data, order and budgets (tau_w with the original's 1/(r+1)^2 weigher, averaged over budgets)",
    "",
    f"| config | method | ours as | orig tau_w | ours tau_w | diff (tol) | orig MAE | ours MAE | diff (tol) | match | exact counts | rel L1 counts | top1/top3 share at {ALLOC_FRAC} orig | ours |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for cfg, rows in comparisons.items():
    for name, r in rows.items():
        so, su = r[f"orig_top1_top3_share_at_{ALLOC_FRAC}"], r[f"ours_top1_top3_share_at_{ALLOC_FRAC}"]
        lines.append(
            f"| {cfg} | {name} | {r['registered_as'] or '(info)'} | {f3(r['orig_wtau_auc'])} | {f3(r['ours_wtau_auc'])} | {r['diff_wtau']:+.4f} ({r['tol_wtau']:.4f}) | "
            f"{f3(r['orig_mae_auc'])} | {f3(r['ours_mae_auc'])} | {r['diff_mae']:+.4f} ({r['tol_mae']:.4f}) | {r['match_wtau'] and r['match_mae']} | "
            f"{r['counts_exact_frac']:.2f} | {r['counts_rel_l1']:.3f} | {so[0]:.3f}/{so[1]:.3f} | {su[0]:.3f}/{su[1]:.3f} |"
        )
lines += ["", "match_method: " + ", ".join(f"{REGISTERED[k]}={v}" for k, v in match_method.items())]
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
