import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import write_json
from meta import metrics_from_matrix

# Table 1 (% removed per step, final size) and Table 3 (Pearson with Arena Elo, Kendall tau original vs SMART) of the NAACL 2025 paper;
# Table 4 random baseline (same size as SMART)
PAPER = {
    "arc": {"n": 3530, "easy": 64.41, "data_contamination": 3.45, "similar": 12.57, "prefiltering": 0.22, "n_kept": 1097,
            "pearson_org": 0.783, "pearson_sub": 0.845, "kendall_tau": 0.951, "pearson_random": 0.774},
    "mmlu": {"n": 14042, "easy": 35.01, "data_contamination": 4.37, "similar": 3.31, "prefiltering": 7.61, "n_kept": 8000,
             "pearson_org": 0.764, "pearson_sub": 0.776, "kendall_tau": 0.978, "pearson_random": 0.767},
    "commonsense_qa": {"n": 1221, "easy": 27.60, "data_contamination": 0.00, "similar": 8.90, "prefiltering": 0.16, "n_kept": 802,
                       "pearson_org": 0.666, "pearson_sub": 0.660, "kendall_tau": 0.965, "pearson_random": 0.659},
}
# lenient: other machine, other library versions
ENV_TOL_PCT, ENV_TOL_REL, ENV_TOL_CORR = 1.0, 0.05, 0.02
MATCH_TOL = 0.02
N_RANDOM = 200

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
elo = orig["elo"]


def stats(vals):
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals))}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


rows = {}
for ds, o in orig["datasets"].items():
    p = PAPER[ds]
    d = np.load(WORK / f"{ds}.npz")
    C, models = d["correct"], o["models"]
    k = len(o["released"])
    easy = set(o["easy_flagged"])
    m = lambda idx: metrics_from_matrix(C, models, idx, elo)

    released = m(o["released"])
    metric_check = all(abs(released[x] - o["metrics_csv_released"][x]) < 1e-12 for x in ("kendall_tau", "pearson_org", "pearson_sub"))
    seeds = {s: m(idx) for s, idx in o["subset_seed"].items()}
    orig_tau = stats([v["kendall_tau"] for v in seeds.values()])
    orig_pear = stats([v["pearson_sub"] for v in seeds.values()])
    rng = np.random.default_rng(0)
    rand = [m(rng.choice(o["n_items"], size=k, replace=False)) for _ in range(N_RANDOM)]
    rand_tau = stats([v["kendall_tau"] for v in rand])
    rand_pear = stats([v["pearson_sub"] for v in rand])

    pct = o["removed_pct"]
    steps = {"easy": pct["easy"], "data_contamination": pct["data_contamination"], "similar": pct["cosine_similar"],
             "prefiltering": pct["anomalous"] + pct["exact_matches"]}
    s10 = seeds["10"]
    env_checks = {
        "n_kept": abs(o["n_kept"] - p["n_kept"]) <= ENV_TOL_REL * p["n_kept"],
        "steps": all(abs(steps[x] - p[x]) <= ENV_TOL_PCT for x in steps),
        "pearson_org": abs(s10["pearson_org"] - p["pearson_org"]) <= ENV_TOL_CORR,
        "pearson_sub": abs(s10["pearson_sub"] - p["pearson_sub"]) <= max(ENV_TOL_CORR, 2 * orig_pear["sd"]),
        "kendall_tau": abs(s10["kendall_tau"] - p["kendall_tau"]) <= max(ENV_TOL_CORR, 2 * orig_tau["sd"]),
    }

    variants = {}
    for name, r in ours["datasets"][ds].items():
        mv = m(r["items"])
        variants[name] = mv | {
            "jaccard_released": jaccard(r["items"], o["released"]),
            "easy_frac": len(set(r["items"]) & easy) / len(r["items"]),
            "seconds": r["seconds"],
        }
    head = variants["sbert_pgold"]
    tol_tau, tol_pear = max(MATCH_TOL, 2 * orig_tau["sd"]), max(MATCH_TOL, 2 * orig_pear["sd"])
    rows[ds] = {
        "paper": p,
        "orig_steps_pct": steps,
        "orig_n_kept": o["n_kept"],
        "released_vs_rerun_jaccard": jaccard(o["released"], o["subset_seed"]["10"]),
        "orig_released": released,
        "orig_seed10": s10,
        "orig_seeds_tau": orig_tau,
        "orig_seeds_pearson": orig_pear,
        "orig_seeds_jaccard_vs_released": stats([jaccard(idx, o["released"]) for idx in o["subset_seed"].values()]),
        "random_tau": rand_tau,
        "random_pearson": rand_pear,
        "easy_frac": {"orig_released": len(set(o["released"]) & easy) / k, "all_items": len(easy) / o["n_items"]},
        "metric_check_csv_vs_matrix": metric_check,
        "env_checks": env_checks,
        "env_ok": all(env_checks.values()),
        "ours": variants,
        "tol_tau": tol_tau,
        "tol_pearson": tol_pear,
        "match_tau": abs(head["kendall_tau"] - s10["kendall_tau"]) <= tol_tau,
        "match_pearson": abs(head["pearson_sub"] - s10["pearson_sub"]) <= tol_pear,
        "filter_seconds": o["filter_seconds"],
    }
    rows[ds]["match_method"] = rows[ds]["match_tau"] and rows[ds]["match_pearson"]

env_ok = all(r["env_ok"] for r in rows.values())
n_match = sum(r["match_method"] for r in rows.values())
if not env_ok:
    status = "blocked"
elif n_match == len(rows):
    status = "reproduced"
elif n_match:
    status = "partial"
else:
    status = "mismatch"
write_json(HERE / "result.json", {"method": "smart_filtering", "status": status, "env_ok": env_ok, "smoke": orig["smoke"], "rows": rows})

f3 = lambda x: f"{x:.3f}"
fs = lambda s: f"{s['mean']:.3f}±{s['sd']:.3f}"
lines = [
    f"# SMART Filtering: {status}" + (" (SMOKE run)" if orig["smoke"] else ""),
    "",
    f"env_ok={env_ok}: the original filtering on the released model outputs reproduces Table 1 (size within {ENV_TOL_REL:.0%}, steps within {ENV_TOL_PCT}pp) "
    f"and Table 3 (within max({ENV_TOL_CORR}, 2sd over seeds)).",
    f"match_method: ours (sbert embedding, metric = p(gold)) at the SMART subset size vs the original seed-10 run: Kendall tau and Pearson with Arena Elo within max({MATCH_TOL}, 2sd).",
    "Pearson/tau as in main.py: accuracies rounded to 3 decimals, tau between full and subset ranking of all tested models, Pearson over the models with an Arena Elo.",
    "",
    "| dataset | env_ok | kept paper / orig | removed % paper (easy/cont/sim/pre) | orig | released = rerun | pearson full paper / orig | pearson sub paper / orig | tau paper / orig | orig seeds tau / pearson | random tau / pearson |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for ds, r in rows.items():
    p, st = r["paper"], r["orig_steps_pct"]
    lines.append(
        f"| {ds} | {r['env_ok']} | {p['n_kept']} / {r['orig_n_kept']} | {p['easy']:.1f}/{p['data_contamination']:.1f}/{p['similar']:.1f}/{p['prefiltering']:.1f} | "
        f"{st['easy']:.1f}/{st['data_contamination']:.1f}/{st['similar']:.1f}/{st['prefiltering']:.1f} | {r['released_vs_rerun_jaccard']:.3f} | "
        f"{p['pearson_org']:.3f} / {f3(r['orig_seed10']['pearson_org'])} | {p['pearson_sub']:.3f} / {f3(r['orig_seed10']['pearson_sub'])} | "
        f"{p['kendall_tau']:.3f} / {f3(r['orig_seed10']['kendall_tau'])} | {fs(r['orig_seeds_tau'])} / {fs(r['orig_seeds_pearson'])} | {fs(r['random_tau'])} / {fs(r['random_pearson'])} |"
    )
lines += [
    "",
    "| dataset | variant | match | tau (orig) | pearson sub (orig) | jaccard vs released | easy share of subset (orig / all items) | seconds |",
    "|---|---|---|---|---|---|---|---|",
]
for ds, r in rows.items():
    for name, v in r["ours"].items():
        match = r["match_method"] if name == "sbert_pgold" else "info"
        lines.append(
            f"| {ds} | {name} | {match} | {f3(v['kendall_tau'])} ({f3(r['orig_seed10']['kendall_tau'])}) | {f3(v['pearson_sub'])} ({f3(r['orig_seed10']['pearson_sub'])}) | "
            f"{v['jaccard_released']:.3f} | {v['easy_frac']:.3f} ({r['easy_frac']['orig_released']:.3f} / {r['easy_frac']['all_items']:.3f}) | {v['seconds']:.0f} |"
        )
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
