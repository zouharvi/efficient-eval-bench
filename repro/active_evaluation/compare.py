import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import write_json
from shared import PAPER, complexity

# annotation complexity is a threshold-crossing statistic over 200 runs, and the paper ran other machines/versions
ENV_REL_TOL = 0.25
ENV_MIN_FRAC = 0.8
MATCH_REL_TOL = 0.25
N_BOOT = 500

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
og = np.load(WORK / "orig_grids.npz")
ug = np.load(WORK / "ours_grids.npz")
rng = np.random.default_rng(0)


def boot(acc, xs):
    # bootstrap over runs; "never reached" counts as the horizon
    n = acc.shape[0]
    vals = []
    for _ in range(N_BOOT):
        c = complexity(acc[rng.integers(0, n, n)].mean(axis=0), xs)
        vals.append(xs[-1] if c is None else c)
    return float(np.std(vals))


def close(a, b, se, rel):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= max(rel * b, 2 * se)


env_cells, match_rows, info_rows = {}, {}, {}
for name, env in orig["envs"].items():
    xs = np.array(env["grid"])
    for algo, r in orig["results"]["real"][name].items():
        paper = PAPER[algo][name]
        se = boot(og[f"real/{name}/{algo}"], xs)
        c = r["annotation_complexity"]
        # paper's "> 10^6" is matched by not reaching 95% within our shorter horizon
        ok = c is None if paper is None else close(c, paper, se, ENV_REL_TOL)
        env_cells[f"{name}/{algo}"] = {"paper": paper, "orig": c, "orig_se": se, "ok": bool(ok)}

    e = orig["results"]["env"][name]
    btm, btm_se = e["BTM"]["grid_complexity"], boot(og[f"env/{name}/BTM"], xs)
    o = ours["results"][name]
    o_se = boot(ug[f"{name}/noise"], xs)
    match_rows[name] = {
        "orig_env": {a: e[a]["grid_complexity"] for a in e},
        "orig_real": {a: orig["results"]["real"][name][a]["grid_complexity"] for a in e},
        "ours_noise": o["noise"]["grid_complexity"],
        "ours_noise_se": o_se,
        "ours_oracle": o["oracle"]["grid_complexity"],
        "orig_btm_se": btm_se,
        "ours_final_acc": o["noise"]["final_accuracy"],
        "match": bool(close(o["noise"]["grid_complexity"], btm, float(np.hypot(o_se, btm_se)), MATCH_REL_TOL)),
    }
    info_rows[name] = {k: env[k] for k in ["n_systems", "n_judgments", "tie_rate", "real_copeland_winners", "env_copeland_winners", "env_mean_winner", "env_pref_max_abs_diff"]}

frac = float(np.mean([c["ok"] for c in env_cells.values()]))
env_ok = frac >= ENV_MIN_FRAC
n_match = sum(r["match"] for r in match_rows.values())
match_method = n_match == len(match_rows)
status = "blocked" if not env_ok else ("reproduced" if match_method else ("partial" if n_match else "mismatch"))
if orig["smoke"]:
    status = f"smoke ({status})"
write_json(HERE / "result.json", {
    "method": "active_evaluation", "status": status, "runs": orig["runs"], "env_ok": env_ok, "env_ok_fraction": frac,
    "summary_transcription_ok": orig["summary_transcription_ok"], "match_method": match_method, "env_cells": env_cells,
    "match": match_rows, "datasets": info_rows,
    "tolerances": {"env_rel": ENV_REL_TOL, "env_min_frac": ENV_MIN_FRAC, "match_rel": MATCH_REL_TOL, "se": "bootstrap over runs"},
})

fmt = lambda v: "-" if v is None else f"{v}"
algos = list(next(iter(orig["results"]["real"].values())).keys())
lines = [
    f"# Active Evaluation (duelnlg): {status}",
    "",
    f"env_ok={env_ok}: original model-free algorithms on the WMT judgments vs Table 10, {frac:.0%} of cells within max({ENV_REL_TOL:.0%}, 2 SE) "
    f"(need {ENV_MIN_FRAC:.0%}); {orig['runs']} runs; summary transcription ok={orig['summary_transcription_ok']}.",
    "Annotation complexity = human annotations until the top system is found in >95% of runs from then on; '-' = not reached within the horizon.",
    "",
    "| dataset | " + " | ".join(f"{a} paper / orig" for a in algos) + " |",
    "|---|" + "---|" * len(algos),
]
for name in orig["envs"]:
    cells = [env_cells[f"{name}/{a}"] for a in algos]
    lines.append(f"| {name} | " + " | ".join(f"{fmt(c['paper'])} / {fmt(c['orig'])}{'' if c['ok'] else ' ✗'}" for c in cells) + " |")
lines += [
    "",
    f"match_method={match_method}: on a dense item x system environment fitted to each dataset (BTL + Gumbel, tie rate matched), "
    f"ours (metric = noise) vs the original Beat-the-Mean within max({MATCH_REL_TOL:.0%}, 2 SE). One annotation = one pairwise duel (orig) or one system score on one item (ours).",
    "",
    "| dataset | systems | ties | orig uniform env / real | orig BTM env / real | orig RMED env / real | ours (noise metric) | ours (oracle metric) | ours final acc | match |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for name, r in match_rows.items():
    oe, orr = r["orig_env"], r["orig_real"]
    lines.append(
        f"| {name} | {info_rows[name]['n_systems']} | {info_rows[name]['tie_rate']:.2f} | {fmt(oe['uniform'])} / {fmt(orr['uniform'])} | "
        f"{fmt(oe['BTM'])}±{r['orig_btm_se']:.0f} / {fmt(orr['BTM'])} | {fmt(oe['RMED'])} / {fmt(orr['RMED'])} | {fmt(r['ours_noise'])}±{r['ours_noise_se']:.0f} | "
        f"{fmt(r['ours_oracle'])} | {r['ours_final_acc']:.3f} | {r['match']} |"
    )
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
