import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# Table 2, Arena-Lite with gpt-4o / gpt-4o-mini judges: needs the authors' all-play-all judgment cache, which is not released
PAPER_TABLE2 = {"4o": {50: 0.905, 100: 0.940, 250: 0.960, 500: 0.970}, "4o-mini": {50: 0.901, 100: 0.919, 250: 0.931, 500: 0.933}}
TOL = 0.01
EST_TOL = 0.005

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
gt = np.array(orig["gt_full_mean"])
sizes, n_trials = orig["sizes"], orig["n_trials"]


def rho(x):
    return float(spearmanr(x, gt).statistic)


def stats(v):
    v = np.asarray(v, dtype=float)
    return {"median": float(np.median(v)), "mean": float(v.mean()), "sd": float(v.std()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")}


rows = {}
for X in sizes:
    keys = [f"{s}_{X}" for s in range(n_trials)]
    o = np.array([rho(orig["trials"][k]["elo"]) for k in keys])
    u = np.array([rho(ours["trials"][k]["estimate"]) for k in keys])
    rr = np.array([rho(orig["trials"][k]["elo_round_robin"]) for k in keys])
    bm = np.array([rho(orig["trials"][k]["baseline_mediated"]) for k in keys])
    bt = np.array([rho(ours["trials"][k]["bt_on_orig_matches"]) for k in keys])
    bt_vs_elo = np.array([float(spearmanr(ours["trials"][k]["bt_on_orig_matches"], orig["trials"][k]["elo"]).statistic) for k in keys])
    d = u - o
    se_d = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    tol = max(TOL, 2 * se_d) if np.isfinite(se_d) else TOL
    d_est = bt - o
    rows[X] = {
        "orig_tournament": stats(o), "ours": stats(u), "diff_mean": float(d.mean()), "diff_se": se_d, "tol": tol,
        "match_method": bool(abs(d.mean()) <= tol),
        "ours_bt_on_orig_matches": stats(bt), "bt_vs_orig_elo_spearman": stats(bt_vs_elo),
        "match_estimator": bool(abs(d_est.mean()) <= EST_TOL),
        "orig_round_robin": stats(rr), "ours_minus_round_robin": float((u - rr).mean()),
        "baseline_mediated": stats(bm),
        "ours_n_items_seen": stats([ours["trials"][k]["n_items_seen"] for k in keys]),
        "orig_n_matches": stats([orig["trials"][k]["n_matches"] for k in keys]),
    }

match_method = all(r["match_method"] for r in rows.values())
match_estimator = all(r["match_estimator"] for r in rows.values())
# env_ok cannot be checked: Table 2 needs gpt-4o judgments of the full grid (paper A.4), not released
env_ok = None
status = "reproduced" if match_method and match_estimator else ("partial" if match_method or match_estimator else "mismatch")
write_json(HERE / "result.json", {
    "method": "arena_lite", "status": status, "env_ok": env_ok,
    "env_reason": "paper Table 2 needs the authors' gpt-4o/gpt-4o-mini all-play-all judgment cache (A.4), not released; no LLM calls are made",
    "match_method": match_method, "match_estimator": match_estimator, "paper_table2": PAPER_TABLE2,
    "models": orig["models"], "n_items": orig["n_items"], "n_missing_scores": orig["n_missing_scores"], "n_trials": n_trials, "smoke": orig["smoke"],
    "rows": {str(k): v for k, v in rows.items()},
})

f = lambda s: f"{s['median']:.3f} ({s['mean']:.3f}±{s['sd']:.3f})"
lines = [
    f"# Arena-Lite: {status}" + (" (SMOKE)" if orig["smoke"] else ""),
    "",
    "env_ok=None: paper Table 2 needs the authors' gpt-4o judgment cache (not released); the original tournament/Elo code runs with a score judge on Arena-Hard-Auto v0.1 (gpt-4-1106-preview judgments vs gpt-4-0314).",
    f"Spearman vs ranking by mean score on all {orig['n_items']} prompts, {len(orig['models'])} models, {n_trials} trials; median (mean±sd).",
    f"match_method={match_method}: |mean(ours - orig tournament)| <= max({TOL}, 2 SE). match_estimator={match_estimator}: our BT on the original's matches within {EST_TOL} of the original Elo.",
    "",
    "| X | paper 4o / 4o-mini | orig tournament | ours | diff (tol) | match | ours BT on orig matches | BT vs orig Elo rank | orig all-play-all | baseline-mediated |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for X, r in rows.items():
    p = PAPER_TABLE2["4o"].get(X), PAPER_TABLE2["4o-mini"].get(X)
    lines.append(
        f"| {X} | {p[0]} / {p[1]} | {f(r['orig_tournament'])} | {f(r['ours'])} | {r['diff_mean']:+.4f} ({r['tol']:.4f}) | {r['match_method']} | "
        f"{f(r['ours_bt_on_orig_matches'])} | {r['bt_vs_orig_elo_spearman']['mean']:.4f} | {f(r['orig_round_robin'])} | {f(r['baseline_mediated'])} |"
    )
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
