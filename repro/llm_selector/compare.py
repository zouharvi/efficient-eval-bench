import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

BASELINES = ["random", "bradley_terry", "confidence", "uncertainty", "most_draws"]
DELTAS = [0.0, 0.01, 0.025, 0.05]
GAP_LEVELS = [0.8, 0.9, 0.95, 1.0]
# arXiv:2510.09418v1: delta=0 from Sec. 4.4.1 text (only three datasets given), delta>0 from Table 1, gaps (%) from Table 2 LLM Selector column
PAPER_EFF = {
    "arena-hard": [58.33, 59.62, 59.62, 58.42],
    "alpacaeval": [None, -7.06, 30.99, 35.85],
    "mt-bench": [40.00, 40.00, 40.00, 42.68],
    "flickr30k": [None, 3.39, 6.25, 36.47],
    "bingo": [None, 7.69, 10.10, -6.00],
    "medi_qa": [50.40, 13.70, 6.00, 0.00],
}
PAPER_GAP = {
    "arena-hard": [11.75, 8.13, 0.00, 0.00],
    "alpacaeval": [4.57, 3.14, 0.00, 0.00],
    "mt-bench": [12.50, 12.50, 0.00, 0.00],
    "flickr30k": [6.20, 3.30, 0.00, 0.00],
    "bingo": [5.33, 2.83, 0.00, 0.00],
    "medi_qa": [2.14, 1.07, 0.00, 0.00],
}
# efficiency is a ratio of two "first budget after which the curve stays at 1" indices, so a few realizations shift it a lot
EFF_TOL, GAP_TOL, ENV_FRAC = 10.0, 2.0, 0.8
AUC_TOL = 0.02

orig = json.loads((WORK / "orig.json").read_text())
ours_meta = json.loads((WORK / "ours.json").read_text())


def first_stable(arr, threshold):
    # orig/main.py:131-136 (find_index_where_all_after_greater_than)
    arr = np.array(arr)
    for i in range(len(arr) - 1):
        if arr[i] >= threshold - 0.01 and np.all(arr[i:] >= threshold - 0.02):
            return i + 1
    return len(arr) - 1


def efficiency(sel, base, best_wr, d):
    # orig/main.py:98-117 and 139-157, confidence threshold c=1
    ident = lambda r: (r[:, :, 1] >= best_wr[:, None] - d - 1e-4).mean(axis=0)
    b = min(first_stable(ident(base[k]), 1) for k in BASELINES)
    i = first_stable(ident(sel), 1)
    return 100 * (b - i) / max(b, i), i, b


def gaps(sel, best_model, best_wr):
    # orig/main.py:160-180 with the paper's identification levels (the code prints 0.7/0.8/0.9/1.0)
    ident = (sel[:, :, 0] == best_model[:, None]).mean(axis=0)
    out = []
    for c in GAP_LEVELS:
        idx = first_stable(ident, c)
        out.append(100 * float(np.percentile(best_wr - sel[:, idx, 1], 95, method="nearest")))
    return out


def evaluate(o, n_real):
    o = {k: v[:n_real] for k, v in o.items()}
    best_model, best_wr = o["random"][:, -1, 0], o["random"][:, -1, 1]
    eff = [efficiency(o["llm_selector"], o, best_wr, d)[0] for d in DELTAS]
    return eff, gaps(o["llm_selector"], best_model, best_wr), best_model, best_wr


def close(ours, paper, tol):
    return [None if p is None else abs(x - p) <= tol for x, p in zip(ours, paper)]


rows, env_cells = {}, {}
n_full = orig["n_real"]
n_options = sorted({min(100, n_full), n_full})
for ds in orig["datasets"]:
    z = np.load(WORK / f"orig_{ds}.npz")
    o = {k: z[k] for k in ["llm_selector", *BASELINES]}
    ours = np.load(WORK / f"ours_{ds}.npz")
    r = {"env": {}}
    for nr in n_options:
        eff, gap, _, _ = evaluate(o, nr)
        ok = close(eff, PAPER_EFF[ds], EFF_TOL) + close(gap, PAPER_GAP[ds], GAP_TOL)
        r["env"][str(nr)] = {"eff": eff, "gap": gap, "cells_ok": ok}
        env_cells.setdefault(nr, []).extend(x for x in ok if x is not None)

    best_model, best_wr = o["random"][:, -1, 0], o["random"][:, -1, 1]
    ident = lambda res: (res[:, :, 0] == best_model[:, None]).astype(float)
    auc_orig = ident(o["llm_selector"]).mean(axis=1)
    r["auc_orig"] = float(auc_orig.mean())
    r["auc_random"] = float(ident(o["random"]).mean(axis=1).mean())
    r["budget_100_orig"] = first_stable(ident(o["llm_selector"]).mean(axis=0), 1)
    for v in ours_meta["variants"]:
        res = ours[v]
        auc = ident(res).mean(axis=1)
        d = auc - auc_orig
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
        tol = max(AUC_TOL, 2 * se)
        n = res.shape[1]
        r[v] = {
            "auc": float(auc.mean()),
            "auc_diff": float(d.mean()),
            "auc_diff_se": se,
            "tol": tol,
            "match": bool(abs(d.mean()) <= tol),
            "budget_100": first_stable(ident(res).mean(axis=0), 1),
            "eff_vs_orig_baselines": [efficiency(res, o, best_wr, dd)[0] for dd in DELTAS],
            "gap_at_frac": {str(f): 100 * float(np.mean(best_wr - res[:, max(0, int(f * n) - 1), 1])) for f in [0.05, 0.1, 0.25, 0.5]},
        }
    n = o["llm_selector"].shape[1]
    r["orig_gap_at_frac"] = {str(f): 100 * float(np.mean(best_wr - o["llm_selector"][:, max(0, int(f * n) - 1), 1])) for f in [0.05, 0.1, 0.25, 0.5]}
    rows[ds] = r

env_frac = {str(nr): float(np.mean(c)) if c else 0.0 for nr, c in env_cells.items()}
env_n = max(env_frac, key=lambda k: env_frac[k])
env_ok = env_frac[env_n] >= ENV_FRAC
match = [rows[ds]["native"]["match"] for ds in rows]
status = "blocked" if not env_ok else ("reproduced" if all(match) else "partial" if any(match) else "mismatch")
write_json(HERE / "result.json", {
    "method": "llm_selector", "status": status, "env_ok": env_ok, "env_frac_cells_ok": env_frac, "env_n_real": int(env_n),
    "match_method": bool(all(match)), "tolerances": {"eff_pp": EFF_TOL, "gap_pp": GAP_TOL, "env_frac": ENV_FRAC, "auc": AUC_TOL},
    "n_real": n_full, "rows": rows, "ours_seconds": ours_meta["seconds"], "first_items": ours_meta["first_items"],
})

f1 = lambda xs: " / ".join("-" if x is None else f"{x:.1f}" for x in xs)
lines = [
    f"# LLM Selector: {status}",
    "",
    f"env_ok={env_ok}: original code vs paper (Table 1 efficiency within {EFF_TOL:.0f}pp, Table 2 gap within {GAP_TOL:.0f}pp); "
    f"cells ok: " + ", ".join(f"{k} realizations {v:.0%}" for k, v in env_frac.items()) + f" (need {ENV_FRAC:.0%})",
    f"match_method: ours (native, all weak judges as metric, baseline outcomes) vs orig, identification-prob AUC over budgets within max({AUC_TOL}, 2 SE paired over {n_full} realizations).",
    "",
    "| dataset | paper eff d=0/1/2.5/5% | orig eff | paper gap 80/90/95/100% | orig gap |",
    "|---|---|---|---|---|",
]
for ds, r in rows.items():
    e = r["env"][env_n]
    lines.append(f"| {ds} | {f1(PAPER_EFF[ds])} | {f1(e['eff'])} | {f1(PAPER_GAP[ds])} | {f1(e['gap'])} |")
lines += [
    "",
    "| dataset | AUC orig | AUC random | AUC ours | diff (tol) | match | AUC ours ensemble | budget to 100% orig / ours | ours eff d=0/1/2.5/5% | mean gap at 10%/25% budget orig / ours (pp) |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for ds, r in rows.items():
    u, e = r["native"], r["ensemble"]
    lines.append(
        f"| {ds} | {r['auc_orig']:.3f} | {r['auc_random']:.3f} | {u['auc']:.3f} | {u['auc_diff']:+.3f} ({u['tol']:.3f}) | {u['match']} | {e['auc']:.3f} | "
        f"{r['budget_100_orig']} / {u['budget_100']} | {f1(u['eff_vs_orig_baselines'])} | "
        f"{r['orig_gap_at_frac']['0.1']:.2f}, {r['orig_gap_at_frac']['0.25']:.2f} / {u['gap_at_frac']['0.1']:.2f}, {u['gap_at_frac']['0.25']:.2f} |"
    )
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
