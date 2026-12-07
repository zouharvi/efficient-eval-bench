import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# Table 2 of arXiv:2601.13885 (orig/experiments/paper.tex in commit 4342cb1): adaptive tau, baseline tau, items
PAPER = {
    "biolaysumm_rougel": (0.957, 0.853, 82),
    "biolaysumm_bertscore": (0.903, 0.743, 88),
    "biolaysumm_fkgl": (0.800, 0.713, 88),
    "govreport_rougel": (0.800, 0.823, 98),
    "truthfulqa_judge": (0.490, 0.400, 93),
    "truthfulqa_bertscore": (0.450, 0.190, 92),
    "flores_bleu": (0.803, 0.580, 92),
    "flores_comet": (0.677, 0.503, 101),
    "nemotron_pii": (0.673, 0.707, 52),
}
PAPER_OVERALL = (0.73, 0.61, 88)
ENV_TAU_TOL, ENV_ITEMS_REL = 0.02, 0.10
TAU_TOL = 0.03

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
hybrid = json.loads((WORK / "hybrid.json").read_text())
datasets = list(orig["datasets"])


def se(x):
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def ms(x):
    return {"mean": float(np.mean(x)), "sd": float(np.std(x))}


rows, all_o, all_u = {}, [], []
for ds in datasets:
    o_runs = orig["datasets"][ds]["runs"]
    u_runs = ours["datasets"][ds]["runs"]
    o_tau = [r["adaptive_tau"] for r in o_runs]
    o_base = [r["baseline_tau"] for r in o_runs]
    o_items = [sum(r["adaptive_items"].values()) for r in o_runs]
    # match uses metric = other temps (no eval responses in calibration, closest to the held-in protocol); self is benchmark use
    u_tau = [r["temps"]["tau"] for r in u_runs]
    u_tau_s = [r["self"]["tau"] for r in u_runs]
    u_items = [sum(r["temps"]["items"].values()) for r in u_runs]
    diff = np.array(u_tau) - np.array(o_tau)
    all_o += o_tau
    all_u += u_tau
    p = PAPER.get(ds)
    env_tol = max(ENV_TAU_TOL, 2 * se(o_tau))
    tol = max(TAU_TOL, 2 * se(diff))
    h = hybrid["datasets"][ds]
    rows[ds] = {
        "paper": dict(zip(["adaptive_tau", "baseline_tau", "items"], p)) if p else None,
        "orig_adaptive_tau": ms(o_tau), "orig_baseline_tau": ms(o_base), "orig_items": ms(o_items),
        "orig_discrimination": orig["datasets"][ds]["summary"]["discrimination"],
        "env_tol": env_tol,
        "env_ok": bool(p) and abs(np.mean(o_tau) - p[0]) <= env_tol,
        "hybrid_orig_calib_temps_tau": ms([r["adaptive_tau"] for r in h["orig_calib_temps"]["runs"]]),
        "hybrid_ours_calib_temps_tau": ms([r["adaptive_tau"] for r in h["ours_calib_temps"]["runs"]]),
        "hybrid_ours_calib_temps_items": ms([sum(r["adaptive_items"].values()) for r in h["ours_calib_temps"]["runs"]]),
        "ours_temps_tau": ms(u_tau), "ours_self_tau": ms(u_tau_s), "ours_items": ms(u_items),
        "ours_minus_orig": {"mean": float(diff.mean()), "se": se(diff)}, "tol": tol,
        "match": abs(float(diff.mean())) <= tol,
    }

o_overall = float(np.mean([np.mean([r["adaptive_tau"] for r in orig["datasets"][ds]["runs"]]) for ds in datasets]))
b_overall = float(np.mean([np.mean([r["baseline_tau"] for r in orig["datasets"][ds]["runs"]]) for ds in datasets]))
i_overall = float(np.mean([rows[ds]["orig_items"]["mean"] for ds in datasets]))
u_overall = float(np.mean([rows[ds]["ours_temps_tau"]["mean"] for ds in datasets]))
diff_all = np.array(all_u) - np.array(all_o)
env_overall_tol = max(ENV_TAU_TOL, 2 * se(all_o))
full = set(datasets) == set(PAPER)
env_ok = full and abs(o_overall - PAPER_OVERALL[0]) <= env_overall_tol and abs(i_overall - PAPER_OVERALL[2]) <= ENV_ITEMS_REL * PAPER_OVERALL[2]
match_tol = max(TAU_TOL, 2 * se(diff_all))
match_method = abs(float(diff_all.mean())) <= match_tol
n_match = sum(r["match"] for r in rows.values())
if not env_ok:
    status = "blocked"
elif match_method and n_match == len(rows):
    status = "reproduced"
elif match_method or n_match >= len(rows) / 2:
    status = "partial"
else:
    status = "mismatch"
if orig["smoke"]:
    status = f"smoke ({status})"

result = {
    "method": "confident_rankings", "status": status, "smoke": orig["smoke"],
    "env_ok": env_ok, "env_overall_tol": env_overall_tol,
    "orig_overall": {"adaptive_tau": o_overall, "baseline_tau": b_overall, "items": i_overall}, "paper_overall": PAPER_OVERALL,
    "ours_overall_tau": u_overall, "ours_minus_orig": {"mean": float(diff_all.mean()), "se": se(diff_all)}, "match_tol": match_tol,
    "match_method": match_method, "n_datasets_match": n_match, "rows": rows,
    "env": orig["env"],
}
write_json(HERE / "result.json", result)

f = lambda d: f"{d['mean']:.3f}±{d['sd']:.2f}"
lines = [
    f"# Confident Rankings (continuous CAT): {status}",
    "",
    f"env_ok={env_ok}: orig overall adaptive tau {o_overall:.3f} (paper {PAPER_OVERALL[0]}, tol {env_overall_tol:.3f}), "
    f"baseline {b_overall:.3f} (paper {PAPER_OVERALL[1]}), items {i_overall:.0f} (paper {PAPER_OVERALL[2]}, tol {ENV_ITEMS_REL:.0%})",
    f"match_method={match_method}: ours - orig adaptive tau = {diff_all.mean():+.3f}±{se(diff_all):.3f} over all runs (tol {match_tol:.3f}); "
    f"{n_match}/{len(rows)} datasets within tol. Ours gets the orig run's item count as budget.",
    "Kendall tau over 4 hold-out models per run; ± is the sd over runs (5 hold-out sets x seeds).",
    "Columns 7-9 change one thing at a time: calibration data (eval models at temps 0.4/0.7/1.0, ours' metric), then calibration formula, then the loop.",
    "",
    "| dataset | paper adapt / base / items | orig adapt | orig base | orig items | env_ok | orig loop, orig calib on eval models | orig loop, our calib | ours | ours items | ours - orig (tol) | match | ours, metric=score (info) |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for ds, r in rows.items():
    p = r["paper"]
    ps = f"{p['adaptive_tau']:.3f} / {p['baseline_tau']:.3f} / {p['items']}" if p else "-"
    lines.append(
        f"| {ds} | {ps} | {f(r['orig_adaptive_tau'])} | {f(r['orig_baseline_tau'])} | {r['orig_items']['mean']:.0f}±{r['orig_items']['sd']:.0f} | {r['env_ok']} | "
        f"{f(r['hybrid_orig_calib_temps_tau'])} | {f(r['hybrid_ours_calib_temps_tau'])} | {f(r['ours_temps_tau'])} | "
        f"{r['ours_items']['mean']:.0f} | {r['ours_minus_orig']['mean']:+.3f} ({r['tol']:.3f}) | {r['match']} | {f(r['ours_self_tau'])} |"
    )
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
