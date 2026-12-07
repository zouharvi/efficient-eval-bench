import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# Sec. 5.1 on Fig. 3(a): "after acquiring labels for only 5 test points, the standard deviation of active testing
# is already as low as it is for i.i.d. acquisition at step 40"; lenient factor for machine/version drift
ENV_RATIO = 1.5
BIAS_SE = 3.0
EST_RTOL = 1e-9
SD_TOL = 0.05
B = 500

O = dict(np.load(WORK / "orig.npz"))
U = dict(np.load(WORK / "ours.npz"))
ours_meta = json.loads((WORK / "ours.json").read_text())
orig_meta = json.loads((WORK / "orig.json").read_text())
MS = [int(m) for m in U["ms"]]
truth = O["true_risk"][:, None]
n = len(truth)

cols = {
    "orig iid (random, R_iid)": O["iid_iid"][:, [m - 1 for m in MS]],
    "orig active testing (GP surrogate, retrained)": O["at_lure"][:, [m - 1 for m in MS]],
    "orig GP surrogate, not retrained": O["at_static_lure"][:, [m - 1 for m in MS]],
    "orig true-loss proposal": O["opt_lure"][:, [m - 1 for m in MS]],
    "ours, q = true loss": U["trueloss"],
    "ours, q = static GP surrogate": U["static"],
    "ours, one model (benchmark call)": U["onemodel"],
}
err = {k: v - truth for k, v in cols.items()}


def summary(e):
    return {"mean": e.mean(0).tolist(), "se": (e.std(0) / np.sqrt(len(e))).tolist(), "sd": e.std(0).tolist(),
            "median_sq": np.median(e**2, 0).tolist()}


stats = {k: summary(e) for k, e in err.items()}
rng = np.random.default_rng(0)
boot_idx = rng.integers(0, n, size=(B, n))


def sd_gap(a, b):
    # mean over budgets of log(sd_a / sd_b), bootstrap over runs (same datasets on both sides)
    f = lambda idx: float(np.mean(np.log(err[a][idx].std(0) / err[b][idx].std(0))))
    stat = f(np.arange(n))
    se = float(np.std([f(i) for i in boot_idx]))
    tol = max(SD_TOL, 2 * se)
    return {"ours": a, "orig": b, "mean_log_sd_ratio": stat, "se": se, "tol": tol, "ok": abs(stat) <= tol}


def unbiased(k):
    s = stats[k]
    return all(abs(m) <= BIAS_SE * se for m, se in zip(s["mean"], s["se"]))


i5, i40 = MS.index(5), MS.index(40)
at_k, iid_k = "orig active testing (GP surrogate, retrained)", "orig iid (random, R_iid)"
env_ratio = stats[at_k]["sd"][i5] / stats[iid_k]["sd"][i40]
env_unbiased = unbiased(at_k)
env_ok = env_ratio <= ENV_RATIO and env_unbiased

def lure(loss, w, M, N):
    # transcribed from orig FancyUnbiasedRiskEstimator (risk_estimators.py:109-124)
    m = np.arange(1, M + 1)
    v = 1 + (N - M) / (N - m) * (1 / ((N - m + 1) * w[:M]) - 1) if M < N else 1
    return float(np.mean(v * loss[:M]))


rep = U["replay_static"]
n_rep = len(rep)
N = O["true_loss_vals"].shape[1]
ref = O["at_static_lure"][:n_rep][:, [m - 1 for m in MS]]
picked_loss = []
for r in range(n_rep):
    rem, ls = list(range(N)), []
    for p in O["at_static_pmf_idx"][r][: max(MS)]:
        ls.append(O["true_loss_vals"][r][rem.pop(p)])
    picked_loss.append(np.array(ls))
tr = O["true_risk"][:n_rep, None]
transcribed = np.array([[lure(picked_loss[r], O["at_static_weights"][r], m, N) for m in MS] for r in range(n_rep)])
transcription_rel = float(np.max(np.abs(transcribed - ref) / tr))
with_our_probs = np.array([[lure(picked_loss[r], U["replay_probs"][r], m, N) for m in MS] for r in range(n_rep)])
est_rel = float(np.max(np.abs(rep - with_our_probs) / tr))
eps_rel = np.abs(rep - ref) / tr
prob_rel = np.abs(U["replay_probs"] - O["at_static_weights"][:n_rep, : max(MS)]) / O["at_static_weights"][:n_rep, : max(MS)]
match_estimator = est_rel <= EST_RTOL and transcription_rel <= EST_RTOL
# the true-loss proposal gives a zero-variance estimate in the original, so only the static surrogate is compared
proposal = [sd_gap("ours, q = static GP surrogate", "orig GP surrogate, not retrained")]
ours_unbiased = {k: unbiased(k) for k in ["ours, q = static GP surrogate"]}
match_proposal = all(p["ok"] for p in proposal) and all(ours_unbiased.values())
method = sd_gap("ours, q = static GP surrogate", at_k)
match_method = method["ok"]

if not env_ok:
    status = "blocked"
elif match_estimator and match_proposal and match_method:
    status = "reproduced"
elif match_estimator and match_proposal:
    status = "partial"
else:
    status = "mismatch"

write_json(HERE / "result.json", {
    "method": "active_testing", "status": status, "n_runs": n, "ms": MS,
    "env_ok": env_ok, "env_sd_ratio_at5_over_iid40": env_ratio, "env_ratio_tol": ENV_RATIO, "env_unbiased": env_unbiased,
    "match_estimator": match_estimator, "estimator_max_rel_diff": est_rel, "transcription_max_rel_diff": transcription_rel, "n_replay": n_rep,
    "eps_effect_rel_diff_to_orig": {"median": float(np.median(eps_rel)), "p99": float(np.quantile(eps_rel, 0.99)), "max": float(eps_rel.max())},
    "eps_effect_prob_rel_diff": {"median": float(np.median(prob_rel)), "max": float(prob_rel.max())},
    "match_proposal": match_proposal, "proposal": proposal, "ours_unbiased": ours_unbiased,
    "match_method": match_method, "method": method,
    "stats": stats, "orig_seconds": orig_meta["seconds"], "ours_seconds": ours_meta["seconds"],
})

show = [1, 5, 10, 20, 40]
lines = [
    f"# Active Testing: {status}",
    "",
    f"Fig. 3(a), GP model / GP surrogate / GP-prior data, N=50 (45 test points), {n} runs. Errors are estimate minus full test loss.",
    f"env_ok={env_ok}: sd(active testing, M=5) / sd(iid, M=40) = {env_ratio:.3f} (paper: about 1, tol {ENV_RATIO}), unbiased within {BIAS_SE} SE at all M: {env_unbiased}",
    f"match_estimator={match_estimator}: ours replaying the original's static-surrogate draws ({n_rep} runs) equals the original LURE formula on our probabilities (max rel diff {est_rel:.1e}; formula vs orig code {transcription_rel:.1e}, tol {EST_RTOL})",
    f"eps effect: our probabilities differ from the original's by median {np.median(prob_rel):.1e} / max {prob_rel.max():.1e} (relative), estimates by median {np.median(eps_rel):.1e} / max {eps_rel.max():.1e} of the true loss",
    "match_proposal=" + str(match_proposal) + ": " + "; ".join(f"{p['ours']} vs {p['orig']}: mean log sd ratio {p['mean_log_sd_ratio']:+.3f} (tol {p['tol']:.3f})" for p in proposal),
    f"match_method={match_method}: ours (static GP surrogate) vs orig active testing (retrained): mean log sd ratio {method['mean_log_sd_ratio']:+.3f} (tol {method['tol']:.3f})",
    "",
    "| estimator | " + " | ".join(f"sd M={m}" for m in show) + " | bias M=5 (SE) | median sq. err M=5 |",
    "|---|" + "---|" * (len(show) + 2),
]
for k, s in stats.items():
    lines.append(f"| {k} | " + " | ".join(f"{s['sd'][MS.index(m)]:.2e}" for m in show)
                 + f" | {s['mean'][i5]:+.1e} ({s['se'][i5]:.1e}) | {s['median_sq'][i5]:.2e} |")
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
