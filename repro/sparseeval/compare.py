import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# SparseEval, Anchor = 100, Table 1 of arXiv:2602.07909 (MAE printed in %, here as a fraction)
PAPER = {
    "arc": (0.01165, 0.917), "gsm8k": (0.01619, 0.936), "hellaswag": (0.00827, 0.918),
    "mmlu": (0.00842, 0.908), "truthfulqa": (0.01027, 0.931), "winogrande": (0.01027, 0.897),
}
# paper ran on GPU with lr 6e-4 (text) vs 5e-4 (code); leave room for that and torch drift
ENV_TOL_MAE, ENV_TOL_TAU = 0.0015, 0.02
TOL_MAE, TOL_TAU = 0.003, 0.02

datasets = sys.argv[1:] or list(PAPER)


def stats(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals)), "n": len(vals)}


def field(runs, k):
    return stats([r[k] if r else None for r in runs])


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


rows = {}
for ds in datasets:
    orig = json.loads((WORK / f"orig_{ds}.json").read_text())
    ours = json.loads((WORK / f"ours_{ds}.json").read_text())
    cross = json.loads((WORK / f"cross_{ds}.json").read_text())
    runs = orig["main_runs"]
    o_mae, o_tau = field(runs, "mae"), field(runs, "tau")
    p_mae, p_tau = PAPER[ds]
    prot = list(ours["protocol"].values())
    u_mae, u_tau = field(prot, "mae"), field(prot, "tau")
    tol_mae, tol_tau = max(TOL_MAE, 2 * o_mae["sd"]), max(TOL_TAU, 2 * o_tau["sd"])
    # paired on identical anchor sets: what replacing the MLP by RidgeCV (or by linear GD) costs
    ridge_minus_mlp = [c["mae"] - r["mae"] for c, r in zip(cross["ridge_on_orig"], runs)]
    lin_minus_mlp = [l["mae"] - r["mae"] if l else None for l, r in zip(orig["linear_on_orig"], runs)]
    ridge_minus_mlp_tau = [c["tau"] - r["tau"] for c, r in zip(cross["ridge_on_orig"], runs)]
    ours_a = ours["protocol"]["42"]["anchors"]
    orig_a = [r["anchors"] for r in runs]
    rows[ds] = {
        "paper_mae": p_mae, "paper_tau": p_tau,
        "orig_mae": o_mae, "orig_tau": o_tau,
        "env_ok": abs(o_mae["mean"] - p_mae) <= max(ENV_TOL_MAE, 2 * o_mae["sd"]) and abs(o_tau["mean"] - p_tau) <= max(ENV_TOL_TAU, 2 * o_tau["sd"]),
        "split_matches_prepare": orig["split_matches_prepare"],
        "init_strategy_orig": orig["init_strategy"],
        "n_train": orig["n_train"],
        "ours_protocol_mae": u_mae, "ours_protocol_tau": u_tau,
        "tol_mae": tol_mae, "tol_tau": tol_tau,
        "match_method": abs(u_mae["mean"] - o_mae["mean"]) <= tol_mae and abs(u_tau["mean"] - o_tau["mean"]) <= tol_tau,
        "ridge_on_orig_anchors_mae": field(cross["ridge_on_orig"], "mae"),
        "ridge_on_orig_anchors_tau": field(cross["ridge_on_orig"], "tau"),
        "linear_gd_on_orig_anchors_mae": field(orig["linear_on_orig"], "mae"),
        "linear_gd_on_orig_anchors_tau": field(orig["linear_on_orig"], "tau"),
        "aggregator_cost_mae_ridge_minus_mlp": stats(ridge_minus_mlp),
        "aggregator_cost_tau_ridge_minus_mlp": stats(ridge_minus_mlp_tau),
        "aggregator_cost_mae_lineargd_minus_mlp": stats(lin_minus_mlp),
        "mlp_on_ours_anchors_mae": field(orig["mlp_on_ours"], "mae"),
        "mlp_on_ours_anchors_tau": field(orig["mlp_on_ours"], "tau"),
        "linear_gd_on_ours_anchors_mae": field(orig["linear_on_ours"], "mae"),
        # selection effect with the aggregator held fixed (orig MLP)
        "selection_effect_mae_ours_minus_orig": field(orig["mlp_on_ours"], "mae")["mean"] - o_mae["mean"],
        "match_selection": abs(field(orig["mlp_on_ours"], "mae")["mean"] - o_mae["mean"]) <= tol_mae,
        "anchor_jaccard_ours_vs_orig": stats([jaccard(ours_a, a) for a in orig_a]),
        "anchor_jaccard_orig_vs_orig": stats([jaccard(orig_a[i], orig_a[j]) for i in range(len(orig_a)) for j in range(i + 1, len(orig_a))]),
        "anchor_jaccard_ours_seeds_vs_42": stats([jaccard(ours_a, r["anchors"]) for s, r in ours["protocol"].items() if s != "42"]),
        "ours_full_all_models": ours["full_all_models"],
        "ours_full_test_models": ours["full_test_models"],
        "orig_main_seconds": orig["main_seconds"],
    }

env = [r["env_ok"] for r in rows.values()]
match = [r["match_method"] for r in rows.values() if r["env_ok"]]
if not any(env):
    status = "blocked"
elif all(env) and all(match):
    status = "reproduced"
elif any(match):
    status = "partial"
else:
    status = "mismatch"
write_json(HERE / "result.json", {"method": "sparseeval", "status": status, "env_ok": all(env), "rows": rows})

pct = lambda d: f"{100 * d['mean']:.3f}±{100 * d['sd']:.3f}"
tau = lambda d: f"{d['mean']:.3f}±{d['sd']:.3f}"
lines = [
    f"# SparseEval: {status}",
    "",
    f"env_ok: original MLP pipeline (10 runs, 100 anchors) within max({100 * ENV_TOL_MAE}pp, 2sd) MAE and max({ENV_TOL_TAU}, 2sd) tau of Table 1.",
    f"match_method: ours (our selection + RidgeCV, train/test split, 5 seeds) vs orig within max({100 * TOL_MAE}pp, 2sd) MAE and max({TOL_TAU}, 2sd) tau.",
    "MAE in %.",
    "",
    "| dataset | paper | orig MLP | env_ok | ours (sel+ridge) | match | ridge on orig anchors | linear GD on orig anchors | MLP on our anchors | ridge-MLP (paired) | jaccard ours/orig | jaccard orig/orig |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for ds, r in rows.items():
    lines.append(
        f"| {ds} | {100 * r['paper_mae']:.3f} / {r['paper_tau']:.3f} | {pct(r['orig_mae'])} / {tau(r['orig_tau'])} | {r['env_ok']} | "
        f"{pct(r['ours_protocol_mae'])} / {tau(r['ours_protocol_tau'])} | {r['match_method']} | "
        f"{pct(r['ridge_on_orig_anchors_mae'])} / {tau(r['ridge_on_orig_anchors_tau'])} | {pct(r['linear_gd_on_orig_anchors_mae'])} | "
        f"{pct(r['mlp_on_ours_anchors_mae'])} / {tau(r['mlp_on_ours_anchors_tau'])} | {pct(r['aggregator_cost_mae_ridge_minus_mlp'])} | "
        f"{r['anchor_jaccard_ours_vs_orig']['mean']:.2f} | {r['anchor_jaccard_orig_vs_orig']['mean']:.2f} |"
    )
lines += ["", "Informational (metric = score on the evaluated models, in-sample fit):", "", "| dataset | ours full, all models (test rows) | ours full, test models only |", "|---|---|---|"]
for ds, r in rows.items():
    a, t = r["ours_full_all_models"], r["ours_full_test_models"]
    lines.append(f"| {ds} | {100 * a['mae']:.3f} / {a['tau']:.3f} | {100 * t['mae']:.3f} / {t['tau']:.3f} |")
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
