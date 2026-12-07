import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# arXiv:2505.15055v3: Table 2 PSN-IRT row, Table 4 (Pearson, subset fit vs full fit), Table 6 Fisher rows (not checkable, see README)
TABLE2 = {"acc": 0.7998, "f1": 0.8538, "auc": 0.8485}
RANK_STABILITY = 1.0
PARAMS = ["difficulty", "discrimination", "guessing", "feasibility"]
TABLE4 = {"0.3": [0.9009, 0.8186, 0.8274, 0.9025], "half": [0.7437, 0.7835, 0.8776, 0.9330], "0.7": [0.9519, 0.7414, 0.8320, 0.9442]}
TABLE6_FISHER = {"400": {"var_w_weak": 0.0049, "var_wo_weak": 0.0033}, "1000": {"var_w_weak": 0.0039, "var_wo_weak": 0.0030}}
TABLE6_ALL = {"var_w_weak": 0.0434, "var_wo_weak": 0.0010}
# lenient: other machine, other torch; one-hot-input MLPs trained for a fixed 30 epochs are seed sensitive
T2_TOL, T4_MEAN_TOL, T4_MAX_TOL, RANK_MIN = 0.01, 0.1, 0.25, 0.9
EQUIV_TOL = 1e-5
FIT_TOL, KENDALL_FLOOR, JACCARD_TOL = 0.05, 0.061, 0.1

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
smoke = orig["smoke"]
o_seeds, u_seeds = list(orig["full"]), list(ours["ours"])
ref = o_seeds[0]


def ms(v):
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}


def jac(x, y):
    x, y = set(x), set(y)
    return len(x & y) / len(x | y)


eq = orig["equivalence"]
equivalence_ok = max(eq.values()) <= EQUIV_TOL
released_ok = all(abs(orig["released_table2"][k] - v) <= 1e-4 for k, v in TABLE2.items()) and all(
    abs(orig["released_table4"][s][k] - v) <= 1e-4 for s, vals in TABLE4.items() for k, v in zip(PARAMS, vals)
)
t2 = {k: ms([orig["table2"][s][k] for s in orig["table2"]]) for k in TABLE2}
t2_ok = all(abs(t2[k]["mean"] - v) <= max(T2_TOL, 2 * t2[k]["sd"]) for k, v in TABLE2.items())
t4_diff = [abs(orig["table4"][s][k] - v) for s, vals in TABLE4.items() for k, v in zip(PARAMS, vals)]
t4_ok = float(np.mean(t4_diff)) <= T4_MEAN_TOL and max(t4_diff) <= T4_MAX_TOL
rank = orig["rank_stability"]["kendall"]
rank_ok = rank >= RANK_MIN
env_ok = equivalence_ok and t2_ok and t4_ok and rank_ok

# fit: Pearson of item parameters against the original seed-3407 full fit
Y = np.load(WORK / "combine.npy")


def canonical(p):
    # 4PL is invariant under (a, b, theta) -> -(a, b, theta) and under (a, c, d) -> (-a, d, c); map every fit to
    # harder items = lower accuracy and median a > 0. Returns the parameters and the sign applied to theta.
    q, s = p.copy(), 1.0
    if pearsonr(q["difficulty"], Y.mean(axis=0))[0] > 0:
        q[["difficulty", "discrimination"]] *= -1
        s = -1.0
    if q["discrimination"].median() < 0:
        q["discrimination"] *= -1
        q[["guessing", "feasibility"]] = q[["feasibility", "guessing"]].values
    return q, s


P = {("orig", s): canonical(pd.read_csv(WORK / f"orig_full_params_{s}.csv"))[0] for s in o_seeds}
P.update({("ours", s): canonical(pd.read_csv(WORK / f"ours_full_params_{s}.csv"))[0] for s in u_seeds})
fit = {}
for k in PARAMS:
    r = P[("orig", ref)][k].values
    oo = [pearsonr(P[("orig", s)][k], r)[0] for s in o_seeds[1:]]
    uo = [pearsonr(P[("ours", s)][k], r)[0] for s in u_seeds]
    fit[k] = {"orig_vs_orig": ms(oo), "ours_vs_orig": ms(uo), "match": float(np.mean(uo)) >= float(np.mean(oo)) - FIT_TOL}
match_fit = all(v["match"] for v in fit.values())

t4_ours_diff = [abs(ours["table4"][s][k] - orig["table4"][s][k]) for s in ours["table4"] for k in PARAMS]
match_table4 = float(np.mean(t4_ours_diff)) <= T4_MEAN_TOL

KS_STR = ["400", "1000"]
o_sel, u_sel = ours["orig_params_our_selection"], ours["ours"]
match_formula = all(o_sel[s][k]["eq4_jaccard"] >= 0.99 for s in o_sel for k in KS_STR)
sel = {}
for k in ["400", "1000"]:
    ko = [o_sel[s][k]["kendall_vs_full"] for s in o_seeds]
    ku = [u_sel[s]["selection"][k]["kendall_vs_full"] for s in u_seeds]
    se = np.hypot(np.std(ko, ddof=1) / np.sqrt(len(ko)) if len(ko) > 1 else 0, np.std(ku, ddof=1) / np.sqrt(len(ku)) if len(ku) > 1 else 0)
    j_oo = [jac(o_sel[a][k]["items"], o_sel[b][k]["items"]) for a, b in itertools.combinations(o_seeds, 2)]
    j_uo = [jac(u_sel[a]["selection"][k]["items"], o_sel[b][k]["items"]) for a in u_seeds for b in o_seeds]
    tol = max(KENDALL_FLOOR, 2 * float(se))
    sel[k] = {
        "orig_kendall": ms(ko),
        "ours_kendall": ms(ku),
        "kendall_tol": tol,
        "orig_var_w_weak": ms([o_sel[s][k]["var_w_weak"] for s in o_seeds]),
        "ours_var_w_weak": ms([u_sel[s]["selection"][k]["var_w_weak"] for s in u_seeds]),
        "orig_var_wo_weak": ms([o_sel[s][k]["var_wo_weak"] for s in o_seeds]),
        "ours_var_wo_weak": ms([u_sel[s]["selection"][k]["var_wo_weak"] for s in u_seeds]),
        "jaccard_orig_orig": ms(j_oo),
        "jaccard_ours_orig": ms(j_uo),
        "ours_canonical_kendall": ms([u_sel[s]["selection_canonical"][k]["kendall_vs_full"] for s in u_seeds]),
        "end_to_end_kendall": ours["end_to_end"][k]["kendall_vs_full"],
        "end_to_end_mae": ours["end_to_end"][k]["mae_vs_full"],
        "match": abs(np.mean(ku) - np.mean(ko)) <= tol and np.mean(j_uo) >= np.mean(j_oo) - JACCARD_TOL,
    }
match_method = all(v["match"] for v in sel.values())

if not env_ok:
    status = "blocked"
elif match_method and match_fit:
    status = "reproduced"
elif match_method or match_fit:
    status = "partial"
else:
    status = "mismatch"
if smoke:
    status = "smoke (" + status + ")"

write_json(
    HERE / "result.json",
    {
        "method": "lost_in_benchmarks",
        "status": status,
        "smoke": smoke,
        "env_ok": env_ok,
        "equivalence_ok": equivalence_ok,
        "equivalence": eq,
        "released_ok": released_ok,
        "released_table2": orig["released_table2"],
        "released_table4": orig["released_table4"],
        "table2": {"paper": TABLE2, "orig": t2, "ok": t2_ok, "runs": orig["table2"]},
        "table4": {"paper": TABLE4, "orig": orig["table4"], "ours": ours["table4"], "ok": t4_ok, "mean_abs_diff": float(np.mean(t4_diff)), "max_abs_diff": max(t4_diff)},
        "rank_stability": {"paper": RANK_STABILITY, "orig": rank, "ok": rank_ok},
        "match_fit": match_fit,
        "fit": fit,
        "match_table4": match_table4,
        "match_formula": match_formula,
        "match_method": match_method,
        "selection": sel,
        "table6_paper_fisher": TABLE6_FISHER,
        "table6_all": {"paper": TABLE6_ALL, "ours": {k: ours["full_all_items"][k] for k in TABLE6_ALL}},
        "seconds": {"orig": orig["seconds"], "ours_end_to_end": ours["end_to_end"]["seconds"]},
    },
)

f = lambda d: f"{d['mean']:.4f}±{d['sd']:.4f}"
lines = [
    f"# Lost in Benchmarks (PSN-IRT): {status}",
    "",
    f"env_ok={env_ok}: fast loader equals original main() ({equivalence_ok}, max diff {max(eq.values()):.1e}); "
    f"Table 2 retrain {t2_ok}; Table 4 retrain {t4_ok} (mean |diff| {np.mean(t4_diff):.3f}, max {max(t4_diff):.3f}); "
    f"rank stability {rank:.4f} ({rank_ok}, raw sign {orig['rank_stability']['kendall_raw']:.4f}). Released outputs reproduce Table 2 and 4 to 1e-4: {released_ok}.",
    "",
    "| Table 2 | paper | released predictions | orig retrain |",
    "|---|---|---|---|",
]
lines += [f"| {k} | {v:.4f} | {orig['released_table2'][k]:.4f} | {f(t2[k])} |" for k, v in TABLE2.items()]
lines += ["", "| Table 4 subset | param | paper | released params | orig retrain (raw sign) | ours (raw sign) |", "|---|---|---|---|---|---|"]
for s, vals in TABLE4.items():
    for k, v in zip(PARAMS, vals):
        lines.append(f"| {s} | {k} | {v:.4f} | {orig['released_table4'][s][k]:.4f} | {orig['table4'][s][k]:.4f} ({orig['table4'][s]['raw'][k]:+.4f}) | {ours['table4'][s][k]:.4f} ({ours['table4'][s]['raw'][k]:+.4f}) |")
lines += [
    "",
    f"match_fit={match_fit}: Pearson of item parameters (full 30-epoch fit, sign-aligned) against orig seed {ref}",
    "",
    "| param | orig other seeds | ours | match |",
    "|---|---|---|---|",
]
lines += [f"| {k} | {f(v['orig_vs_orig'])} | {f(v['ours_vs_orig'])} | {v['match']} |" for k, v in fit.items()]
lines += [
    "",
    f"match_method={match_method}: Fisher top-k at mean theta, Kendall tau of the 12-model ranking vs all {len(P[('orig', ref)])} items. "
    f"Our _fisher_select on orig params equals Eq. 4: {match_formula}. Share of items with d < c, orig / ours: "
    f"{np.mean([o_sel[s]['share_d_below_c'] for s in o_seeds]):.3f} / {np.mean([u_sel[s]['share_d_below_c'] for s in u_seeds]):.3f}. Table 6 Fisher variance (paper, w/ / w/o weak): "
    + ", ".join(f"top {k} {v['var_w_weak']} / {v['var_wo_weak']}" for k, v in TABLE6_FISHER.items()),
    "",
    "| k | orig params | ours | tol | ours, canonical params | end-to-end | var w/ weak orig / ours | var w/o weak orig / ours | jaccard orig/orig | jaccard ours/orig | match |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for k, v in sel.items():
    lines.append(
        f"| {k} | {f(v['orig_kendall'])} | {f(v['ours_kendall'])} | {v['kendall_tol']:.3f} | {f(v['ours_canonical_kendall'])} | {v['end_to_end_kendall']:.4f} | "
        f"{f(v['orig_var_w_weak'])} / {f(v['ours_var_w_weak'])} | {f(v['orig_var_wo_weak'])} / {f(v['ours_var_wo_weak'])} | "
        f"{f(v['jaccard_orig_orig'])} | {f(v['jaccard_ours_orig'])} | {v['match']} |"
    )
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
