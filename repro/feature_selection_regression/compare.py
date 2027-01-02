import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# arXiv:2605.25773 appendix L, "In-distribution" rows: 10% coreset, M=30, 7 OpenLLM datasets, 5 seeds
# Agg-MAE in % (Table 3), Kendall tau (Table 4), +- = 95% bootstrap CI half-width
PAPER = {
    "mrmr_pp": {"mae": 1.5373, "mae_ci": 0.041, "tau": 0.8351, "tau_ci": 0.0036},
    "mrmr_plus": {"mae": 1.7922, "mae_ci": 0.063, "tau": 0.8227, "tau_ci": 0.0045},
    "random": {"mae": 2.8035, "mae_ci": 0.19, "tau": 0.7698, "tau_ci": 0.012},
}
LABEL = {"mrmr_pp": "mRMR++ (KRR d=2)", "mrmr_plus": "mRMR+ (ridge)", "random": "Random"}
# tutorial.ipynb cell 16
NOTEBOOK = {"coreset_size": 58, "coreset_first20": [0, 411, 431, 592, 1041, 864, 1167, 281, 871, 1028, 686, 423, 655, 382, 1126, 598, 1116, 626, 751, 497],
            "mae": 0.0268, "rmse": 0.0332}
# different machines and library versions: lenient on the paper, tight on ours vs orig (same machine)
ENV_REL_TOL, ENV_TAU_TOL = 0.05, 0.02
# PRED_TOL: float32 (orig) vs float64 (ours) regressors on the same coreset
MATCH_MAE_FLOOR, MATCH_TAU_FLOOR, PRED_TOL = 0.0005, 0.005, 1e-5
SYNTH_REL_FLOOR = 0.05

orig_meta = json.loads((WORK / "orig.json").read_text())
ours_meta = json.loads((WORK / "ours.json").read_text())
datasets = list(orig_meta["datasets"])
n_seeds = len(orig_meta["seeds"])


def tau(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(kendalltau(a, b).statistic)


def seed_metrics(true, src, tgt, p_test, p_train):
    # method_runner.py:447-462: MAE/RMSE on target models, tau on source+target concatenated
    r = p_test - true[tgt]
    return {
        "mae": float(np.abs(r).mean()),
        "rmse": float(np.sqrt((r ** 2).mean())),
        "tau": tau(np.concatenate([true[src], true[tgt]]), np.concatenate([p_train, p_test])),
        "tau_test": tau(true[tgt], p_test),
        "sigma": float(true[tgt].std()),
    }


def aggregate(per_ds):
    # appendix C eq. 25-27: per seed, datasets weighted by 1/sigma_d of the test models' scores; tau is a plain mean
    agg = {k: [] for k in ["mae", "rmse", "tau", "tau_test", "mae_unweighted"]}
    for s in range(n_seeds):
        w = np.array([1 / per_ds[d][s]["sigma"] for d in per_ds])
        w /= w.sum()
        for k in ["mae", "rmse"]:
            agg[k].append(float(w @ np.array([per_ds[d][s][k] for d in per_ds])))
        for k in ["tau", "tau_test"]:
            agg[k].append(float(np.mean([per_ds[d][s][k] for d in per_ds])))
        agg["mae_unweighted"].append(float(np.mean([per_ds[d][s]["mae"] for d in per_ds])))
    return {k: np.array(v) for k, v in agg.items()}


def sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def se(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


orig_ds, ours_ds, comp = {m: {} for m in PAPER}, {m: {} for m in ["mrmr_plus", "mrmr_pp"]}, {}
for d in datasets:
    o, u = np.load(WORK / f"orig_{d}.npz"), np.load(WORK / f"ours_{d}.npz")
    true = np.load(WORK / f"scores_{d}.npy").astype(np.float64).mean(1)
    src, tgt = o["source"], o["target"]
    for m in PAPER:
        orig_ds[m][d] = [seed_metrics(true, src[s], tgt[s], o[f"{m}_pred_test"][s], o[f"{m}_pred_train"][s]) for s in range(n_seeds)]
    comp[d] = {}
    for m in ours_ds:
        ours_ds[m][d] = [seed_metrics(true, src[s], tgt[s], u[f"{m}_pred_test"][s], u[f"{m}_pred_train"][s]) for s in range(n_seeds)]
        jac = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(o[f"{m}_coreset"], u[f"{m}_coreset"])]
        # first position where the greedy orders diverge (coreset length if identical)
        first = [int(np.argmax(a != b)) if (a != b).any() else len(a) for a, b in zip(o[f"{m}_coreset"], u[f"{m}_coreset"])]
        self_mae = [float(np.abs(u["selfmetric_pred_all"][t] - true[t]).mean()) for t in tgt]
        comp[d][m] = {
            "coreset_f32_equal_frac": float(np.mean([np.array_equal(a, b) for a, b in zip(o[f"{m}_coreset"], u[f"{m}_coreset_f32"])])),
            "coreset_equal_frac": float(np.mean([np.array_equal(a, b) for a, b in zip(o[f"{m}_coreset"], u[f"{m}_coreset"])])),
            "jaccard_mean": float(np.mean(jac)),
            "first_diff_pos_median": float(np.median(first)),
            "fixed_coreset_max_pred_diff": float(np.abs(u[f"{m}_fixed_pred_test"] - o[f"{m}_pred_test"]).max()),
            # the wrapper on the source models should be exactly our class-level float64 run
            "wrapper_coreset_equal_frac": float(np.mean([np.array_equal(a, b) for a, b in zip(u[f"{m}_coreset"], u[f"{m}_wrapper_coreset"])])),
            "wrapper_max_pred_diff": float(np.abs(u[f"{m}_wrapper_pred_train"] - u[f"{m}_pred_train"]).max()),
            "orig_mae": float(np.mean([r["mae"] for r in orig_ds[m][d]])),
            "ours_mae": float(np.mean([r["mae"] for r in ours_ds[m][d]])),
            "ours_selfmetric_mae": float(np.mean(self_mae)),
        }

orig_agg = {m: aggregate(orig_ds[m]) for m in PAPER}
ours_agg = {m: aggregate(ours_ds[m]) for m in ours_ds}

env = {}
for m, p in PAPER.items():
    a = orig_agg[m]
    mae_pp, tau_m = 100 * float(a["mae"].mean()), float(a["tau"].mean())
    tol_mae = max(ENV_REL_TOL * p["mae"], 2 * 100 * sd(a["mae"]), p["mae_ci"])
    tol_tau = max(ENV_TAU_TOL, 2 * sd(a["tau"]), p["tau_ci"])
    env[m] = {
        "paper_mae_pp": p["mae"], "orig_mae_pp": mae_pp, "orig_mae_pp_sd": 100 * float(a["mae"].std(ddof=1)) if n_seeds > 1 else 0.0,
        "orig_mae_unweighted_pp": 100 * float(a["mae_unweighted"].mean()), "orig_rmse_pp": 100 * float(a["rmse"].mean()),
        "paper_tau": p["tau"], "orig_tau": tau_m, "orig_tau_test_only": float(a["tau_test"].mean()),
        "tol_mae_pp": tol_mae, "tol_tau": tol_tau,
        "ok": abs(mae_pp - p["mae"]) <= tol_mae and abs(tau_m - p["tau"]) <= tol_tau,
    }
nb = orig_meta["notebook"]
notebook_ok = nb["coreset_first20"] == NOTEBOOK["coreset_first20"] and abs(nb["mae"] - NOTEBOOK["mae"]) < 5e-5 and abs(nb["rmse"] - NOTEBOOK["rmse"]) < 5e-5
full = not orig_meta.get("smoke") and len(datasets) == 7
env_ok = env["mrmr_pp"]["ok"] and env["mrmr_plus"]["ok"]

match = {}
for m in ours_ds:
    dm, dt = ours_agg[m]["mae"] - orig_agg[m]["mae"], ours_agg[m]["tau"] - orig_agg[m]["tau"]
    tol_m, tol_t = max(MATCH_MAE_FLOOR, 2 * se(dm)), max(MATCH_TAU_FLOOR, 2 * se(dt))
    match[m] = {
        "orig_mae_pp": 100 * float(orig_agg[m]["mae"].mean()), "ours_mae_pp": 100 * float(ours_agg[m]["mae"].mean()),
        "orig_tau": float(orig_agg[m]["tau"].mean()), "ours_tau": float(ours_agg[m]["tau"].mean()),
        "diff_mae": float(dm.mean()), "tol_mae": tol_m, "diff_tau": float(dt.mean()), "tol_tau": tol_t,
        "coreset_equal_frac": float(np.mean([comp[d][m]["coreset_equal_frac"] for d in datasets])),
        "coreset_f32_equal_frac": float(np.mean([comp[d][m]["coreset_f32_equal_frac"] for d in datasets])),
        "fixed_coreset_max_pred_diff": float(max(comp[d][m]["fixed_coreset_max_pred_diff"] for d in datasets)),
        "wrapper_max_pred_diff": float(max(comp[d][m]["wrapper_max_pred_diff"] for d in datasets)),
        "wrapper_coreset_equal_frac": float(np.mean([comp[d][m]["wrapper_coreset_equal_frac"] for d in datasets])),
        "ours_selfmetric_mae_pp": 100 * float(np.mean([comp[d][m]["ours_selfmetric_mae"] for d in datasets])),
    }
    match[m]["ok"] = abs(match[m]["diff_mae"]) <= tol_m and abs(match[m]["diff_tau"]) <= tol_t
match_selection = all(match[m]["coreset_f32_equal_frac"] == 1.0 for m in match)
match_regressor = all(match[m]["fixed_coreset_max_pred_diff"] <= PRED_TOL for m in match)
match_wrapper = all(match[m]["wrapper_max_pred_diff"] <= PRED_TOL and match[m]["wrapper_coreset_equal_frac"] == 1.0 for m in match)
match_binary = all(match[m]["ok"] for m in match)

so, su = np.load(WORK / "orig_synth.npz"), np.load(WORK / "ours_synth.npz")
synth = {}
for m in ours_ds:
    true = [S[t].mean(1) for S, t in zip(so["scores"], so["target"])]
    eo = np.array([np.abs(p - y).mean() for p, y in zip(so[f"{m}_pred_test"], true)])
    eu = np.array([np.abs(p - y).mean() for p, y in zip(su[f"{m}_pred_test"], true)])
    tol = max(SYNTH_REL_FLOOR * eo.mean(), 2 * se(eu - eo))
    synth[m] = {
        "orig_mae": float(eo.mean()), "ours_mae": float(eu.mean()), "tol": tol, "ok": abs(eu.mean() - eo.mean()) <= tol,
        "jaccard_mean": float(np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(so[f"{m}_coreset"], su[f"{m}_coreset"])])),
        "fixed_coreset_max_pred_diff": float(np.abs(su[f"{m}_fixed_pred_test"] - so[f"{m}_pred_test"]).max()),
        "orig_tau_test": float(np.mean([tau(y, p) for p, y in zip(so[f"{m}_pred_test"], true)])),
        "ours_tau_test": float(np.mean([tau(y, p) for p, y in zip(su[f"{m}_pred_test"], true)])),
    }
match_continuous = all(s["ok"] for s in synth.values())

if not env_ok:
    status = "blocked"
elif match_binary and match_continuous:
    status = "reproduced"
elif match_binary or match_continuous:
    status = "partial"
else:
    status = "mismatch"
if not full:
    status = f"smoke ({status})"

write_json(HERE / "result.json", {
    "method": "feature_selection_regression", "status": status, "full_run": full,
    "env_ok": env_ok, "notebook_ok": notebook_ok, "match_method": match_binary, "match_selection": match_selection,
    "match_regressor": match_regressor, "match_wrapper": match_wrapper, "match_continuous": match_continuous,
    "env": env, "notebook": {"orig": nb, "expected": NOTEBOOK}, "match": match, "synth": synth, "datasets": comp,
    "orig_per_dataset": {m: {d: v for d, v in orig_ds[m].items()} for m in orig_ds},
    "ours_per_dataset": {m: {d: v for d, v in ours_ds[m].items()} for m in ours_ds},
    "seeds": orig_meta["seeds"],
})

L = [f"# Feature selection + regression (mRMR): {status}", ""]
L.append(f"env_ok={env_ok}: original code vs appendix L in-distribution rows (Agg-MAE in %, Kendall tau on source+target), "
         f"{len(datasets)} datasets x {n_seeds} seeds, 10% coreset, M=30")
L.append(f"notebook_ok={notebook_ok}: tutorial.ipynb arc_challenge 5% seed 0 coreset prefix and MAE {nb['mae']:.4f} / RMSE {nb['rmse']:.4f} (printed 0.0268 / 0.0332)")
L += ["", "| method | paper MAE | orig MAE | tol | paper tau | orig tau | tol | orig tau (test only) | ok |", "|---|---|---|---|---|---|---|---|---|"]
for m, e in env.items():
    L.append(f"| {LABEL[m]} | {e['paper_mae_pp']:.3f} | {e['orig_mae_pp']:.3f}±{e['orig_mae_pp_sd']:.3f} | {e['tol_mae_pp']:.3f} | "
             f"{e['paper_tau']:.4f} | {e['orig_tau']:.4f} | {e['tol_tau']:.3f} | {e['orig_tau_test_only']:.4f} | {e['ok']} |")
L += ["", f"match_method={match_binary} (ours MRMRPred under the original protocol, float64 as the benchmark runs it)", "",
      f"match_selection={match_selection} (ours on the original's float32 input picks the identical ordered coreset), "
      f"match_regressor={match_regressor} (same coreset, |pred diff| <= {PRED_TOL}), match_wrapper={match_wrapper} "
      f"(feature_selection_regression_budgets on the source models == our class-level run)", "",
      "| method | orig MAE | ours MAE | diff (tol) | orig tau | ours tau | diff (tol) | coresets identical f32 / f64 | same-coreset max diff | wrapper max diff | ours benchmark setting MAE |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for m, r in match.items():
    L.append(f"| {LABEL[m]} | {r['orig_mae_pp']:.3f} | {r['ours_mae_pp']:.3f} | {100 * r['diff_mae']:+.3f} ({100 * r['tol_mae']:.3f}) | "
             f"{r['orig_tau']:.4f} | {r['ours_tau']:.4f} | {r['diff_tau']:+.4f} ({r['tol_tau']:.4f}) | {r['coreset_f32_equal_frac']:.2f} / {r['coreset_equal_frac']:.2f} | "
             f"{r['fixed_coreset_max_pred_diff']:.1e} | {r['wrapper_max_pred_diff']:.1e} | {r['ours_selfmetric_mae_pp']:.3f} |")
L += ["", "MAE in % (unweighted mean over datasets for the last column: one call on all models with metric = score, in-sample, informational).", "",
      "| dataset | method | orig MAE | ours MAE | coresets identical f32 / f64 | jaccard f64 | first diff pos f64 | ours benchmark setting MAE |", "|---|---|---|---|---|---|---|---|"]
for d in datasets:
    for m, c in comp[d].items():
        L.append(f"| {d} | {LABEL[m]} | {100 * c['orig_mae']:.3f} | {100 * c['ours_mae']:.3f} | {c['coreset_f32_equal_frac']:.2f} / {c['coreset_equal_frac']:.2f} | "
                 f"{c['jaccard_mean']:.2f} | {c['first_diff_pos_median']:.0f} | {100 * c['ours_selfmetric_mae']:.3f} |")
L += ["", f"match_continuous={match_continuous}: synthetic continuous matrix ({orig_meta['synth']['n_models']} models x {orig_meta['synth']['n_items']} items, "
      f"30 source, coreset {orig_meta['synth']['coreset']}), orig KSG+LNC k=8 vs ours, MAE (not %)", "",
      "| method | orig MAE | ours MAE | tol | orig tau (test) | ours tau (test) | jaccard | same-coreset max diff |", "|---|---|---|---|---|---|---|---|"]
for m, s in synth.items():
    L.append(f"| {LABEL[m]} | {s['orig_mae']:.4f} | {s['ours_mae']:.4f} | {s['tol']:.4f} | {s['orig_tau_test']:.4f} | {s['ours_tau_test']:.4f} | "
             f"{s['jaccard_mean']:.2f} | {s['fixed_coreset_max_pred_diff']:.1e} |")
(HERE / "report.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
