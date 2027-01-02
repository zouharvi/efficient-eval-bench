import json
import sys

import numpy as np

from common_syrs import DATASETS, FRACS, HERE, SMOKE, WORK

sys.path.insert(0, str(HERE.parent))
from common import write_json

# Table 2 of arXiv:2606.07726, identification accuracy (%) averaged over the 15 datasets, rounded down to 0.1
PAPER = {
    "syrs": [83.5, 95.1, 98.5, 99.6, 99.9, 99.9, 100.0],
    "sr": [72.4, 89.7, 95.9, 98.2, 99.3, 99.8, 99.9],
    "syus": [39.1, 46.8, 52.0, 56.5, 61.0, 65.3, 68.7],
}
PCTS = [f"{int(round(f * 100))}" for f in FRACS]
# different machine and numpy than the paper: 2pp or 2 SE, plus the 0.1 rounding
ENV_TOL_PP = 2.0
# same machine, ours vs orig: 1pp or 2 SE of the difference
MATCH_TOL_PP = 1.0

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
npz = {ds: np.load(WORK / f"orig_{ds}.npz") for ds in DATASETS}


def avg(per_ds):
    # mean over datasets of per-dataset accuracies (%), SE from the binomial variance of each dataset
    p = np.array([x[0] for x in per_ds])
    n = np.array([x[1] for x in per_ds])
    return 100 * p.mean(), 100 * np.sqrt((p * (1 - p) / n).sum()) / len(p)


def orig_acc(ds, alg, pct):
    a = npz[ds][f"{alg}_{pct}"]
    return float((a == 0).mean()), len(a)


def ours_acc(ds, mode, pct, field):
    runs = ours["results"][ds][mode]
    sel = [next(row for row in rows if row["pct"] == pct)[field] for rows in runs.values()]
    best = orig["datasets"][ds]["true_best_arm"]
    return float(np.mean(np.array(sel) == best)), len(sel)


env, match = {}, {}
for i, pct in enumerate(PCTS):
    env[pct] = {}
    for alg in PAPER:
        m, se = avg([orig_acc(ds, alg, pct) for ds in DATASETS])
        tol = max(ENV_TOL_PP, 2 * se) + 0.1
        env[pct][alg] = {"paper": PAPER[alg][i], "orig": m, "se": se, "tol": tol, "ok": abs(m - PAPER[alg][i]) <= tol}
    o, o_se = avg([orig_acc(ds, "syrs", pct) for ds in DATASETS])
    row = {"orig": o, "orig_se": o_se}
    for key, mode, field in [("ours_est", "native", "argmax_est"), ("ours_survivor", "native", "survivor"),
                             ("paired_survivor", "paired", "survivor"), ("sorted_est", "sorted", "argmax_est"), ("sorted_survivor", "sorted", "survivor")]:
        m, se = avg([ours_acc(ds, mode, pct, field) for ds in DATASETS])
        tol = max(MATCH_TOL_PP, 2 * np.hypot(se, o_se))
        row[key] = {"acc": m, "se": se, "diff": m - o, "tol": tol, "ok": abs(m - o) <= tol}
    match[pct] = row

# per-run agreement and schedules on the shared task sequences
paired, sched = {}, {}
for ds in DATASETS:
    paired[ds], sched[ds] = {}, {}
    for pct in PCTS:
        runs = ours["results"][ds]["paired"]
        o = npz[ds][f"syrs_{pct}"]
        surv = np.array([next(r for r in runs[str(i)] if r["pct"] == pct)["survivor"] for i in range(len(runs))])
        paired[ds][pct] = float((surv == o[:len(surv)]).mean())
        nk_o = npz[ds][f"nk_{pct}"][1:]
        r0 = next(r for r in ours["results"][ds]["native"]["0"] if r["pct"] == pct)
        nk_u = np.array(r0["nk"] or [0])
        n = min(len(nk_o), len(nk_u))
        orow = next(r for r in orig["datasets"][ds]["rows"] if r["pct"] == pct)
        sched[ds][pct] = {
            "budget": r0["budget"],
            "orig_spent": orow["spent_schedule"],
            "ours_spent_phases": r0["spent_phases"],
            "ours_spent_total": r0["spent_total"],
            "orig_final_nk": int(nk_o[-1]),
            "ours_final_nk": int(nk_u[-1]),
            "max_abs_nk_diff": int(np.abs(nk_o[:n] - nk_u[:n]).max()),
            "frac_phases_equal": float((nk_o[:n] == nk_u[:n]).mean()),
        }

env_ok = all(env[p]["syrs"]["ok"] for p in PCTS)
m_est = all(match[p]["ours_est"]["ok"] for p in PCTS)
m_surv = all(match[p]["ours_survivor"]["ok"] for p in PCTS)
if not env_ok:
    status = "blocked"
else:
    status = "reproduced" if m_est and m_surv else ("partial" if m_est or m_surv else "mismatch")
if SMOKE:
    status = f"smoke ({status}, not a result)"

write_json(HERE / "result.json", {
    "method": "syrs_bandit", "status": status, "smoke": SMOKE, "datasets": DATASETS,
    "env_ok": env_ok, "match_method": m_est, "match_survivor": m_surv,
    "env": env, "match": match, "paired_agreement": paired, "schedule": sched,
    "k_runs_orig": orig["k_runs"], "n_runs_ours": ours["n_runs"],
    "true_best_arm": {ds: orig["datasets"][ds]["true_best_arm"] for ds in DATASETS},
    "top2_gap": {ds: orig["datasets"][ds]["top2_gap"] for ds in DATASETS},
    "env_snapshot": {"orig": orig["env"], "ours": ours["env"]},
})

f = lambda d: f"{d['acc']:.1f}{'' if d['ok'] else ' ✗'}"
lines = [
    f"# SySRs: {status}",
    "",
    f"env_ok={env_ok}: original Smart-SR reproduces Table 2 SySRs row within max({ENV_TOL_PP}pp, 2 SE)+0.1 at every budget ({len(DATASETS)} datasets, k={orig['k_runs']}).",
    f"match_method={m_est} (ours, best = argmax of returned estimates), match_survivor={m_surv} (ours, last model not eliminated); tol max({MATCH_TOL_PP}pp, 2 SE).",
    "Identification accuracy in %, averaged over datasets.",
    "",
    "| budget | paper SySRs | orig SySRs | paper SR / orig | paper SyUS / orig | ours est | ours survivor | paired survivor | sorted est | sorted survivor |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for p in PCTS:
    e, m = env[p], match[p]
    lines.append(
        f"| {p}% | {e['syrs']['paper']:.1f} | {e['syrs']['orig']:.1f}±{e['syrs']['se']:.1f}{'' if e['syrs']['ok'] else ' ✗'} | "
        f"{e['sr']['paper']:.1f} / {e['sr']['orig']:.1f} | {e['syus']['paper']:.1f} / {e['syus']['orig']:.1f} | "
        f"{f(m['ours_est'])} | {f(m['ours_survivor'])} | {f(m['paired_survivor'])} | {f(m['sorted_est'])} | {f(m['sorted_survivor'])} |"
    )
lines += ["", "Same task sequence as the original (paired): fraction of runs where our survivor equals the original's pick, and schedules (cumulative items per phase).", "",
          "| dataset | agreement 8/20/35% | max nk diff 8/20/35% | orig / ours final nk at 35% | spent at 35%: budget / orig / ours phases / ours total |",
          "|---|---|---|---|---|"]
for ds in DATASETS:
    a, s = paired[ds], sched[ds]
    pick = [p for p in ("8", "20", "35") if p in s]
    lines.append(f"| {ds} | {' / '.join(f'{a[p]:.2f}' for p in pick)} | {' / '.join(str(s[p]['max_abs_nk_diff']) for p in pick)} | "
                 f"{s['35']['orig_final_nk']} / {s['35']['ours_final_nk']} | {s['35']['budget']} / {s['35']['orig_spent']} / {s['35']['ours_spent_phases']} / {s['35']['ours_spent_total']} |")
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
