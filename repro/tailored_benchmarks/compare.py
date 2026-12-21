import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# Table 1 of arXiv:2502.13576, TailoredBench at 30 inference counts: (Kendall tau, MAE)
PAPER = {"arc_challenge": (0.756, 0.028), "hellaswag": (0.913, 0.018), "gsm8k": (0.863, 0.033)}
# lenient: paper ran other machines and library versions (100 runs, joblib workers seeded by nothing)
ENV_MAE, ENV_TAU = 0.01, 0.02
# same data and machine
TOL_MAE, TOL_TAU = 0.003, 0.02
TOL_COMP_MAE, TOL_COMP_TAU = 0.002, 0.02

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())


def ms(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}


def se_diff(a, b):
    return float(np.sqrt(a["sd"] ** 2 / a["n"] + b["sd"] ** 2 / b["n"]))


rows = {}
for ds in orig["datasets"]:
    o = sorted((r for r in orig["results"] if r["dataset"] == ds), key=lambda r: r["run"])
    om, ot = ms([r["mae"] for r in o]), ms([r["tau"] for r in o])
    p_tau, p_mae = PAPER[ds]
    row = {
        "paper": {"tau": p_tau, "mae": p_mae},
        "orig": {"mae": om, "tau": ot, "n_sources": ms([r["n_sources"] for r in o]), "seconds": ms([r["seconds"] for r in o])},
        "env_ok": bool(abs(om["mean"] - p_mae) <= max(ENV_MAE, 2 * om["sd"]) and abs(ot["mean"] - p_tau) <= max(ENV_TAU, 2 * ot["sd"])),
        "gset_jaccard_orig_runs": None,
    }
    if len(o) > 1:
        g = [set(r["gset"]) for r in o]
        row["gset_jaccard_orig_runs"] = float(np.mean([len(a & b) / len(a | b) for i, a in enumerate(g) for b in g[i + 1:]]))
    for v in ours["variants"]:
        u = sorted((r for r in ours["results"] if r["dataset"] == ds and r["variant"] == v), key=lambda r: r["seed"])
        um, ut = ms([r["mae"] for r in u]), ms([r["tau"] for r in u])
        d = {"mae": um, "tau": ut, "seconds": ms([r["seconds"] for r in u])}
        if v == "orig_sets":
            # paired with the original run whose sets were handed over
            dm = ms([a["mae"] - b["mae"] for a, b in zip(u, o)])
            dt = ms([a["tau"] - b["tau"] for a, b in zip(u, o)])
            de = [np.abs(np.array(a["estimates"]) - np.array(b["estimates"])).max() for a, b in zip(u, o)]
            tm, tt = max(TOL_COMP_MAE, 2 * dm["sd"] / np.sqrt(dm["n"])), max(TOL_COMP_TAU, 2 * dt["sd"] / np.sqrt(dt["n"]))
            d.update({"diff_mae": dm, "diff_tau": dt, "max_abs_estimate_diff": float(max(de)), "tol_mae": tm, "tol_tau": tt,
                      "match": bool(abs(dm["mean"]) <= tm and abs(dt["mean"]) <= tt)})
        else:
            tm, tt = max(TOL_MAE, 2 * se_diff(um, om)), max(TOL_TAU, 2 * se_diff(ut, ot))
            d.update({"diff_mae": um["mean"] - om["mean"], "diff_tau": ut["mean"] - ot["mean"], "tol_mae": tm, "tol_tau": tt,
                      "match": bool(abs(um["mean"] - om["mean"]) <= tm and abs(ut["mean"] - ot["mean"]) <= tt)})
        row[v] = d
    row["match_method"] = row["default"]["match"]
    row["match_components"] = row["orig_sets"]["match"]
    rows[ds] = row

env_ok = all(r["env_ok"] for r in rows.values())
match_method = all(r["match_method"] for r in rows.values())
any_match = any(r["match_method"] or r["match_components"] or r["g10"]["match"] for r in rows.values())
status = "blocked" if not env_ok else "reproduced" if match_method else "partial" if any_match else "mismatch"
write_json(HERE / "result.json", {"method": "tailored_benchmarks", "status": status, "env_ok": env_ok, "match_method": match_method,
                                  "runs": orig["runs"], "rows": rows})

f = lambda d: f"{d['mean']:.4f}±{d['sd']:.4f}"
lines = [
    f"# TailoredBench: {status}",
    "",
    f"env_ok={env_ok}: original code (N-set 30 = G-set 10 + 20, {orig['runs']} runs) within max({ENV_MAE}, 2sd) MAE and max({ENV_TAU}, 2sd) tau of Table 1.",
    f"match_method: ours as the benchmark calls it (g_frac=0.5) vs orig, within max({TOL_MAE}, 2SE) MAE and max({TOL_TAU}, 2SE) tau.",
    "orig_sets: ours (g_frac=1/3) given the original's G-set and per-target N-sets of the same run; paired diff, informational component check.",
    "Cells: MAE / tau over target models, mean±sd over runs.",
    "",
    "| dataset | paper | orig | env_ok | ours default | match | ours g10 | match | ours orig_sets | max est diff | match | orig n_sources | G-set jaccard orig/orig |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for ds, r in rows.items():
    o, a, b, c = r["orig"], r["default"], r["g10"], r["orig_sets"]
    jac = "-" if r["gset_jaccard_orig_runs"] is None else f"{r['gset_jaccard_orig_runs']:.2f}"
    lines.append(
        f"| {ds} | {r['paper']['mae']:.3f} / {r['paper']['tau']:.3f} | {f(o['mae'])} / {f(o['tau'])} | {r['env_ok']} | "
        f"{f(a['mae'])} / {f(a['tau'])} | {a['match']} | {f(b['mae'])} / {f(b['tau'])} | {b['match']} | "
        f"{f(c['mae'])} / {f(c['tau'])} | {c['max_abs_estimate_diff']:.2e} | {c['match']} | {o['n_sources']['mean']:.1f} | {jac} |"
    )
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
