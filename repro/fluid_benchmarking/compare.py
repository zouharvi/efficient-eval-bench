import json
import sys
from pathlib import Path

import numpy as np
import scipy.stats

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# declared before running: paired difference over the 36 (LM, benchmark) cells, both algorithms are deterministic
MAE_FLOOR = 0.005
TAU_FLOOR = 0.03
RELEASED_MIN_FRAC = 0.99

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
budgets = [str(n) for n in orig["budgets"]]
cells = [tuple(k.split("__")) for k in orig["cells"]]


def tau(x, y):
    return float(scipy.stats.kendalltau(x, y).correlation)


def cell_metrics(est_fn, n):
    mae, taus = [], []
    for lm, b in cells:
        rows = orig["summary"]["true0"][lm][b]
        truth = [r["full_accuracy"] for r in rows.values()]
        est = [est_fn(lm, b, c, n) for c in rows]
        mae.append(float(np.mean(np.abs(np.array(est) - np.array(truth)))))
        taus.append(tau(est, truth))
    return np.array(mae), np.array(taus)


def orig_fn(config, field):
    return lambda lm, b, c, n: orig["summary"][config][lm][b][c][field][n]


def ours_fn(kind):
    return lambda lm, b, c, n: ours["results"][kind][lm][b]["rows"][c]["estimate"][n]


def paired(x, y, floor):
    d = x - y
    d = d[~np.isnan(d)]
    tol = max(floor, 2 * float(np.std(d, ddof=1)) / np.sqrt(len(d)))
    return {"mean_diff": float(np.mean(d)), "tol": tol, "ok": bool(abs(np.mean(d)) <= tol)}


def ours_vs_orig(kind, n):
    vals = [
        (r["jaccard"][n], r["theta"][n], orig["summary"][f"{kind}0"][lm][b][c]["ability"][n])
        for lm, b in cells
        for c, r in ours["results"][kind][lm][b]["rows"].items()
    ]
    jac, th_ours, th_orig = map(np.array, zip(*vals))
    return {"jaccard_mean": float(np.mean(jac)), "jaccard_min": float(np.min(jac)),
            "theta_absdiff_median": float(np.nanmedian(np.abs(th_ours - th_orig)))}


def estimator_component(n):
    th, est = [], []
    for lm, b in cells:
        for c, r in ours["results"]["est"][lm][b]["rows"].items():
            o = orig["summary"]["true0"][lm][b][c]
            th.append(abs(r["theta"][n] - o["ability"][n]))
            est.append(abs(r["estimate"][n] - o["plugin"][n]))
    th, est = np.array(th), np.array(est)
    return {"theta_absdiff_max": float(np.nanmax(th)), "theta_frac_within_1e-3": float(np.nanmean(th < 1e-3)),
            "theta_nan": int(np.isnan(th).sum()), "estimate_absdiff_max": float(np.nanmax(est))}


rows = {}
for n in budgets:
    m = {}
    for name, fn in [
        ("ours_inj", ours_fn("inj")), ("ours_heur", ours_fn("heur")),
        ("orig_inj0_plugin", orig_fn("inj0", "plugin")), ("orig_heur0_plugin", orig_fn("heur0", "plugin")),
        ("orig_true0_plugin", orig_fn("true0", "plugin")), ("orig_paper_plugin", orig_fn("paper", "plugin")),
        ("orig_paper_irt_only", orig_fn("paper", "irt_only")),
    ]:
        m[name] = cell_metrics(fn, n)
    # the paper ranks by ability; ability is monotone in the IRT-only accuracy, so its tau is the original's native tau
    for config in ["inj0", "heur0", "true0", "paper"]:
        m[f"orig_{config}_ability"] = (None, cell_metrics(orig_fn(config, "ability"), n)[1])
    r = {k: {"mae": None if v[0] is None else float(np.mean(v[0])), "tau": float(np.nanmean(v[1]))} for k, v in m.items()}
    r["match_method"] = {
        "mae": paired(m["ours_inj"][0], m["orig_inj0_plugin"][0], MAE_FLOOR),
        "tau": paired(m["ours_inj"][1], m["orig_inj0_ability"][1], TAU_FLOOR),
    }
    r["match_method"]["ok"] = r["match_method"]["mae"]["ok"] and r["match_method"]["tau"]["ok"]
    r["match_loop"] = {
        "mae": paired(m["ours_heur"][0], m["orig_heur0_plugin"][0], MAE_FLOOR),
        "tau": paired(m["ours_heur"][1], m["orig_heur0_ability"][1], TAU_FLOOR),
    }
    r["match_loop"]["ok"] = r["match_loop"]["mae"]["ok"] and r["match_loop"]["tau"]["ok"]
    r["selection_inj"] = ours_vs_orig("inj", n)
    r["selection_heur"] = ours_vs_orig("heur", n)
    r["estimator"] = estimator_component(n)
    rows[n] = r

first_diff = {
    kind: float(np.median([r["first_diff"] for lm, b in cells for r in ours["results"][kind][lm][b]["rows"].values()]))
    for kind in ["inj", "heur"]
}
param_diff = max(ours["results"][k][lm][b]["param_diff"] for k in ["inj", "heur"] for lm, b in cells)
rel = orig["released"]
released_ok = rel["rows"] > 0 and rel["rows_same_items"] / rel["rows"] >= RELEASED_MIN_FRAC
env_ok = bool(orig["demo"]["ok"] and released_ok)
n_match = sum(r["match_method"]["ok"] for r in rows.values())
if not env_ok:
    status = "blocked"
elif n_match == len(rows):
    status = "reproduced"
elif n_match > 0:
    status = "partial"
else:
    status = "mismatch"

write_json(HERE / "result.json", {
    "method": "fluid_benchmarking", "status": status, "env_ok": env_ok, "demo": orig["demo"], "released": rel,
    "released_ok": released_ok, "param_diff_max": param_diff, "first_diff_median_at_500": first_diff,
    "clipped": orig["clipped"], "start_paper": orig["start_paper"], "rows": rows,
})

f = lambda d: f"{d['mae']:.4f} / {d['tau']:.3f}" if d["mae"] is not None else f"- / {d['tau']:.3f}"
ok = lambda d: f"{'ok' if d['ok'] else 'FAIL'} ({d['mae']['mean_diff']:+.4f}±{d['mae']['tol']:.4f}, {d['tau']['mean_diff']:+.3f}±{d['tau']['tol']:.3f})"
lines = [
    f"# Fluid Benchmarking: {status}",
    "",
    f"env_ok={env_ok}: demo notebook printout reproduced={orig['demo']['ok']} ({orig['demo']['abilities']}); "
    f"released experiments.jsonl rows with identical items_fb {rel['rows_same_items']}/{rel['rows']}, "
    f"max ability diff on those {rel['max_ability_diff_on_same_items']:.2e}",
    "",
    f"Our (a, b) vs the parameters given to the original: max abs diff {param_diff:.2e}. "
    f"Median first position where our administered items differ from the original's (n=500): {first_diff}.",
    "",
    "MAE vs full accuracy / Kendall tau across checkpoints, mean over 36 (LM, benchmark) cells.",
    "",
    "| n | ours inj | orig inj0 (plugin / ability tau) | match_method | ours heur | orig heur0 | match_loop | orig true0 | orig paper | jaccard inj / heur | estimator θ within 1e-3 |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for n, r in rows.items():
    lines.append(
        f"| {n} | {f(r['ours_inj'])} | {r['orig_inj0_plugin']['mae']:.4f} / {r['orig_inj0_ability']['tau']:.3f} | {ok(r['match_method'])} | "
        f"{f(r['ours_heur'])} | {r['orig_heur0_plugin']['mae']:.4f} / {r['orig_heur0_ability']['tau']:.3f} | {ok(r['match_loop'])} | "
        f"{r['orig_true0_plugin']['mae']:.4f} / {r['orig_true0_ability']['tau']:.3f} | {r['orig_paper_plugin']['mae']:.4f} / {r['orig_paper_ability']['tau']:.3f} | "
        f"{r['selection_inj']['jaccard_mean']:.2f} / {r['selection_heur']['jaccard_mean']:.2f} | {r['estimator']['theta_frac_within_1e-3']:.3f} |"
    )
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
