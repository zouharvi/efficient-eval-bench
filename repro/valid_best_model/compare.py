import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "orig"))
from common import write_json
from make_budget_to_95_csvs import _bootstrap_cells_to

# Figure 1: LLM calls (post warm-up) to reach 95% top-1 accuracy. "saved" is printed on the figure;
# the bar ends are read off the 0-200k axis (about +-5k). Bench 1 = MMLU-Pro, Bench 2 = BBH composite (Sec. 4)
PAPER = {
    "MMLU_0.02": {"bench": "Bench 1", "ucbe": 182e3, "pulse": 98e3, "saved": 46},
    "MMLU_0.03": {"bench": "Bench 1", "ucbe": 143e3, "pulse": 96e3, "saved": 33},
    "bbh_0.02": {"bench": "Bench 2", "ucbe": 104e3, "pulse": 80e3, "saved": 23},
    "bbh_0.03": {"bench": "Bench 2", "ucbe": 87e3, "pulse": 68e3, "saved": 22},
}
SWAP = {"MMLU_0.02": "bbh_0.02", "MMLU_0.03": "bbh_0.03", "bbh_0.02": "MMLU_0.02", "bbh_0.03": "MMLU_0.03"}
THR, B = 0.95, 200
# lenient: different machine, library versions, fewer seeds than the paper's 500
ENV_SAVED_PP = 10.0
ENV_ABS_REL = 0.25
MATCH_REL = 0.10

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
grid = np.array(ours["grid"])
batch = orig["batch"]


def crossing(mean_curve, x):
    above = np.where(mean_curve >= THR)[0]
    return float(x[above[0]]) if above.size else np.nan


def boot(raws, x, seed=0):
    # paired bootstrap over seeds (UCB-E and PULSE share the init mask per seed); never-crossing resamples are nan
    rng = np.random.default_rng(seed)
    n = raws[0].shape[0]
    out = np.full((B, len(raws)), np.nan)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        for k, r in enumerate(raws):
            out[b, k] = crossing(r[idx].mean(axis=0), x)
    return out


def ms(v):
    # mean, sd over resamples that reach 95%, and the share that never does; nan when most never do
    never = float(np.mean(~np.isfinite(v)))
    v = v[np.isfinite(v)]
    if never >= 0.5 or v.size < 2:
        return (np.nan, np.nan, never)
    return (float(v.mean()), float(v.std(ddof=1)), never)


rows = {}
for key in orig["settings"]:
    fam, d = key.split("_")
    ucbe = np.load(WORK / f"orig_top1_{fam}_{d}_std_wor.npy").astype(float)
    pulse = np.load(WORK / f"orig_top1_{fam}_{d}_cv_wor.npy").astype(float)
    L = min(ucbe.shape[1], pulse.shape[1])
    ucbe, pulse = ucbe[:, :L], pulse[:, :L]
    x = np.arange(L) * batch
    # the original's own estimator (make_budget_to_95_csvs.py), on its native per-step axis
    native = {k: _bootstrap_cells_to(THR, r, x, B=B) for k, r in [("ucbe", ucbe), ("pulse", pulse)]}
    bt = boot([ucbe, pulse], x)
    saved = 100 * (1 - bt[:, 1] / bt[:, 0])
    saved_m, saved_sd, _ = ms(saved)
    p = PAPER.get(key)
    r = {
        "paper": p,
        "orig_ucbe_b95": native["ucbe"], "orig_pulse_b95": native["pulse"],
        "orig_saved_pct": [saved_m, saved_sd],
        "orig_final_acc": {"ucbe": float(ucbe[:, -1].mean()), "pulse": float(pulse[:, -1].mean())},
        "n_seeds_orig": int(ucbe.shape[0]),
    }
    if p:
        tol = max(ENV_SAVED_PP, 2 * saved_sd) if np.isfinite(saved_sd) else ENV_SAVED_PP
        r["env_tol_pp"] = tol
        r["env_ok"] = bool(np.isfinite(saved_m) and abs(saved_m - p["saved"]) <= tol)
        r["abs_ok"] = bool(all(native[k][0] is not None and abs(native[k][0] - p[k]) <= ENV_ABS_REL * p[k] for k in ["ucbe", "pulse"]))
        q = PAPER[SWAP[key]]
        r["env_ok_if_bench_swapped"] = bool(np.isfinite(saved_m) and abs(saved_m - q["saved"]) <= tol)

    # ours vs orig on the common grid (post warm-up budget)
    cols = grid // batch
    cols = cols[cols < L]
    g = grid[: len(cols)]
    o_ucbe, o_pulse = ucbe[:, cols], pulse[:, cols]
    om = np.load(WORK / f"ours_top1_{fam}_{d}_matched.npy").astype(float)[:, : len(cols)]
    od = np.load(WORK / f"ours_top1_{fam}_{d}_default.npy").astype(float)[:, : len(cols)]
    bg = boot([o_ucbe, o_pulse], g)
    bo = boot([om, od], g, seed=1)
    pulse_g, ucbe_g = ms(bg[:, 1]), ms(bg[:, 0])
    ours_g, ours_def = ms(bo[:, 0]), ms(bo[:, 1])
    r.update({
        "grid_step": int(grid[1] - grid[0]) if len(grid) > 1 else None,
        "orig_ucbe_b95_grid": ucbe_g, "orig_pulse_b95_grid": pulse_g,
        "ours_b95_grid": ours_g, "ours_default_b95_grid": ours_def,
        "acc_curve": {"budget": g.tolist(), "orig_ucbe": o_ucbe.mean(0).tolist(), "orig_pulse": o_pulse.mean(0).tolist(),
                      "ours": om.mean(0).tolist(), "ours_default": od.mean(0).tolist()},
        "mean_abs_acc_diff_ours_vs_pulse": float(np.abs(om.mean(0) - o_pulse.mean(0)).mean()),
        "mean_acc_diff_ours_vs_ucbe": float((om.mean(0) - o_ucbe.mean(0)).mean()),
        "n_seeds_ours": int(om.shape[0]),
    })
    if np.isfinite(ours_g[0]) and np.isfinite(pulse_g[0]):
        tol = max(MATCH_REL * pulse_g[0], 2 * float(np.hypot(ours_g[1], pulse_g[1])))
        r["match_tol"] = tol
        r["match_method"] = bool(abs(ours_g[0] - pulse_g[0]) <= tol)
    else:
        r["match_tol"] = None
        r["match_method"] = False
    rows[key] = r

env_ok = all(r.get("env_ok", False) for r in rows.values())
matches = [r["match_method"] for r in rows.values()]
if not env_ok:
    status = "blocked"
elif all(matches):
    status = "reproduced"
elif any(matches):
    status = "partial"
else:
    status = "mismatch"
smoke = orig.get("smoke") or ours.get("smoke")
write_json(HERE / "result.json", {"method": "valid_best_model", "status": status, "smoke": smoke, "env_ok": env_ok,
                                  "match_method": all(matches), "rows": rows})


def f(v, scale=1e3):
    if v is None or v[0] is None or not np.isfinite(v[0]):
        return "never"
    return f"{v[0] / scale:.0f}±{v[1] / scale:.0f}k"


lines = [
    f"# Valid Best Model (PULSE): {status}" + (" (SMOKE, not a result)" if smoke else ""),
    "",
    f"env_ok: original PULSE saving vs UCB-E within max({ENV_SAVED_PP:.0f}pp, 2sd) of Figure 1. "
    f"Budgets = LLM calls after the warm-up batch to reach {THR:.0%} top-1 accuracy (bootstrap mean±sd over seeds).",
    f"match_method: ours (batch 64, same total spend) vs original PULSE on a {grid[1] - grid[0] if len(grid) > 1 else 0}-call grid, "
    f"within max({MATCH_REL:.0%}, 2sd).",
    "",
    "| setting | paper UCB-E / PULSE / saved | orig UCB-E | orig PULSE | orig saved | env_ok | ours | ours default (5% batch) | match | mean abs acc diff ours-PULSE | final acc UCB-E / PULSE / ours |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for k, r in rows.items():
    p = r["paper"]
    ps = f"{p['ucbe'] / 1e3:.0f}k / {p['pulse'] / 1e3:.0f}k / {p['saved']}%" if p else "-"
    sv = r["orig_saved_pct"]
    fa = r["orig_final_acc"]
    lines.append(
        f"| {p['bench'] if p else ''} {k} | {ps} | {f(r['orig_ucbe_b95'])} | {f(r['orig_pulse_b95'])} | "
        f"{sv[0]:.0f}±{sv[1]:.0f}% | {r.get('env_ok')} | {f(r['ours_b95_grid'])} | {f(r['ours_default_b95_grid'])} | "
        f"{r['match_method']} | {r['mean_abs_acc_diff_ours_vs_pulse']:.3f} | "
        f"{fa['ucbe']:.2f} / {fa['pulse']:.2f} / {r['acc_curve']['ours'][-1]:.2f} |"
    )
lines += ["", "Informational: env_ok if Bench 1/2 were swapped (Bench 1 = BBH): "
          + ", ".join(f"{k}={r.get('env_ok_if_bench_swapped')}" for k, r in rows.items())
          + "; absolute bar ends within 25%: " + ", ".join(f"{k}={r.get('abs_ok')}" for k, r in rows.items())]
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
