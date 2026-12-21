import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# Table 1 of arXiv:2506.07673v2, n=50, estimation gap in % averaged over the 19 benchmarks, 100 trials
PAPER = {
    "interpolation": {"aipw": 3.2, "random": 4.8},
    "extrapolation": {"aipw": 4.0, "random": 4.6},
}
# paper values are rounded to 0.1 pp
ENV_TOL_PP = 0.15
# float32 (orig) vs float64 (ours) Ridge on the same coreset
EST_TOL = 1e-4
GAP_FLOOR = 0.001

orig_meta = json.loads((WORK / "orig.json").read_text())
ours_meta = json.loads((WORK / "ours.json").read_text())
datasets = list(orig_meta["datasets"])


def per_seed_gap(est, real):
    return np.abs(est - real).mean(axis=1)


splits = {}
for split in PAPER:
    per_ds, seed_gaps = {}, {k: [] for k in ["aipw", "random", "patched", "native"]}
    max_est_diff = 0.0
    for d in datasets:
        o = np.load(WORK / f"orig_{d}.npz")
        u = np.load(WORK / f"ours_{d}.npz")
        real = o[f"{split}_real"]
        g = {
            "aipw": per_seed_gap(o[f"{split}_aipw"], real),
            "random": per_seed_gap(o[f"{split}_random"], real),
            "patched": per_seed_gap(u[f"{split}_patched"], real),
            "native": per_seed_gap(u[f"{split}_native"], real),
        }
        selfm = u[f"{split}_selfmetric"]
        diff = float(np.abs(u[f"{split}_patched"] - o[f"{split}_aipw"]).max())
        max_est_diff = max(max_est_diff, diff)
        for k, v in g.items():
            seed_gaps[k].append(v)
        per_ds[d] = {f"{k}_gap": float(v.mean()) for k, v in g.items()}
        per_ds[d]["selfmetric_gap"] = float(np.abs(selfm - real[: len(selfm)]).mean())
        per_ds[d]["max_abs_est_diff_same_coreset"] = diff
    # benchmark-averaged gap per seed, as in Table 1
    avg = {k: np.mean(np.stack(v), axis=0) for k, v in seed_gaps.items()}
    se = {k: float(v.std(ddof=1) / np.sqrt(len(v))) for k, v in avg.items()}
    tol = max(GAP_FLOOR, 2 * float(np.hypot(se["aipw"], se["native"])))
    orig_pp = {k: 100 * float(avg[k].mean()) for k in ["aipw", "random"]}
    splits[split] = {
        "paper_pp": PAPER[split],
        "orig_pp": orig_pp,
        "env_ok": all(abs(orig_pp[k] - PAPER[split][k]) <= ENV_TOL_PP for k in PAPER[split]),
        "orig_aipw_gap": float(avg["aipw"].mean()),
        "ours_patched_gap": float(avg["patched"].mean()),
        "ours_native_gap": float(avg["native"].mean()),
        "ours_selfmetric_gap": float(np.mean([r["selfmetric_gap"] for r in per_ds.values()])),
        "se": se,
        "tol": tol,
        "max_abs_est_diff_same_coreset": max_est_diff,
        "match_estimator": max_est_diff <= EST_TOL,
        "match_method": abs(avg["native"].mean() - avg["aipw"].mean()) <= tol,
        "datasets": per_ds,
    }

env_ok = all(s["env_ok"] for s in splits.values())
match_est = all(s["match_estimator"] for s in splits.values())
match_method = all(s["match_method"] for s in splits.values())
if not env_ok:
    status = "blocked"
elif match_est and match_method:
    status = "reproduced"
elif match_est or match_method:
    status = "partial"
else:
    status = "mismatch"
write_json(HERE / "result.json", {
    "method": "misses_the_mark", "status": status, "env_ok": env_ok,
    "match_estimator": match_est, "match_method": match_method, "splits": splits,
})

lines = [f"# Misses the Mark (AIPW): {status}", ""]
for split, s in splits.items():
    lines += [
        f"## {split}",
        "",
        f"env_ok={s['env_ok']}: orig AIPW {s['orig_pp']['aipw']:.2f} pp (paper {s['paper_pp']['aipw']}), "
        f"orig Random {s['orig_pp']['random']:.2f} pp (paper {s['paper_pp']['random']}), tol {ENV_TOL_PP} pp",
        f"match_estimator={s['match_estimator']}: max |ours - orig| on the same coreset = {s['max_abs_est_diff_same_coreset']:.2e} (tol {EST_TOL})",
        f"match_method={s['match_method']}: ours (own RNG) {s['ours_native_gap']:.4f} vs orig {s['orig_aipw_gap']:.4f}, tol {s['tol']:.4f}",
        f"informational: ours with metric = score for every model (target's own column is a feature) {s['ours_selfmetric_gap']:.4f}",
        "",
        "| dataset | orig AIPW | orig Random | ours same coreset | ours own RNG | ours metric=score | max est diff |",
        "|---|---|---|---|---|---|---|",
    ]
    for d, r in s["datasets"].items():
        lines.append(
            f"| {d} | {r['aipw_gap']:.4f} | {r['random_gap']:.4f} | {r['patched_gap']:.4f} | {r['native_gap']:.4f} | "
            f"{r['selfmetric_gap']:.4f} | {r['max_abs_est_diff_same_coreset']:.1e} |"
        )
    lines.append("")
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
