import json
import sys

import numpy as np
from scipy.stats import kendalltau

from atlas_data import BENCHMARKS, FIXED_K, HERE, ORIG, SES, WORK, read_csv

sys.path.insert(0, str(HERE.parent))
from common import write_json

# summary_pirt_mae_sd_se.csv prints MAE with full precision; our replay of 04_pirt_accuracy.r must hit it exactly
ENV_TOL = 1e-6
# EAP replay against the R run's per-step theta/se (written with 15 significant digits)
REPLAY_TOL = 1e-4
TOL = 0.005


def stats(vals):
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals))}


def jaccard(x, y):
    x, y = set(x), set(y)
    return len(x & y) / len(x | y)


rows = {}
for b in BENCHMARKS:
    fo, fu = WORK / f"orig_{b}.json", WORK / f"ours_{b}.json"
    if not (fo.exists() and fu.exists()):
        rows[b] = {"missing": [str(f.name) for f in (fo, fu) if not f.exists()]}
        continue
    orig, ours = json.loads(fo.read_text()), json.loads(fu.read_text())
    actual = {r["model"]: float(r["actual_accuracy"]) for r in read_csv(ORIG / b / "actual_accuracy.csv")}
    names = ours["names"]
    truth = np.array([actual[n] for n in names])

    def score(est):
        e = np.array([np.nan if v is None else v for v in est], dtype=float)
        ok = ~np.isnan(e)
        return {"mae": float(np.mean(np.abs(e[ok] - truth[ok]))), "tau": float(kendalltau(e[ok], truth[ok])[0])}

    rel = orig["released"]
    r = {
        "n_models": len(names),
        "n_items_bank": orig["n_items_bank"],
        "n_items_test": orig["n_items_test"],
        "ks": ours["ks"],
        "released": {se: {k: rel[se][k] for k in ("mae", "printed_mae", "n_items_mean", "replay_max_dtheta", "replay_max_dse",
                                                   "replay_top5_frac", "replay_first_frac")} for se in SES},
    }
    for se in SES:
        r["released"][se].update(score([rel[se]["pirt"].get(n) for n in names]))
    r["env_ok"] = bool(orig["max_actual_diff"] <= 1e-9 and all(
        rel[se]["printed_mae"] is not None and abs(rel[se]["mae"] - rel[se]["printed_mae"]) <= ENV_TOL for se in SES))
    r["transcription_ok"] = bool(all(
        rel[se]["replay_max_dtheta"] <= REPLAY_TOL and rel[se]["replay_max_dse"] <= REPLAY_TOL
        and (rel[se]["replay_top5_frac"] or 0) >= 0.99 for se in SES))

    seeds = list(orig["transcribed"].keys())
    tr = orig["transcribed"]
    trans = {}
    for label in ["fixed30"] + SES:
        sc = [score([tr[s][n][label]["pirt"] for n in names]) for s in seeds]
        trans[label] = {"mae": stats([x["mae"] for x in sc]), "tau": stats([x["tau"] for x in sc]),
                        "n_items_mean": float(np.mean([len(tr[seeds[0]][n][label]["items"]) for n in names]))}
    r["orig_transcribed"] = trans
    r["orig_cat_ok"] = bool(all(abs(trans[se]["mae"]["mean"] - rel[se]["mae"]) <= max(TOL, 2 * trans[se]["mae"]["sd"]) for se in SES))

    ref = trans["fixed30"]["mae"]
    tol = max(TOL, 2 * ref["sd"])
    r["tol"] = tol
    k30 = str(FIXED_K)

    def ours_row(variant):
        if variant not in ours:
            return None
        v = ours[variant]
        row = {k: score(v[k]["estimate"]) for k in map(str, ours["ks"])}
        row["jaccard_vs_orig_fixed30"] = float(np.mean([np.mean([jaccard(v[k30]["items"][i], tr[s][n]["fixed30"]["items"])
                                                                 for i, n in enumerate(names)]) for s in seeds]))
        for key in ("fit", "params", "n_train_models", "seconds"):
            if key in v:
                row[key] = v[key]
        return row

    r["ours_orig_params"] = ours_row("orig_params")
    r["ours_own_fit_train"] = ours_row("own_fit_train")
    r["ours_full_test"] = ours_row("full_test")
    r["jaccard_orig_seed0_vs_seed1"] = float(np.mean([jaccard(tr[seeds[0]][n]["fixed30"]["items"], tr[seeds[1]][n]["fixed30"]["items"]) for n in names]))
    r["jaccard_released03_vs_transcribed"] = float(np.mean([jaccard(rel["0.3"]["items"][n][:FIXED_K], tr[seeds[0]][n]["fixed30"]["items"])
                                                            for n in names if n in rel["0.3"]["items"]]))

    est = ours["estimator_on_released"]
    r["ours_estimator_on_released"] = {se: score(est[se]["params"]) for se in SES}
    r["match_estimator"] = bool(all(abs(r["ours_estimator_on_released"][se]["mae"] - rel[se]["mae"]) <= TOL for se in SES))
    r["match_components"] = bool(abs(r["ours_orig_params"][k30]["mae"] - ref["mean"]) <= tol)
    # headline: our fit + selection + estimator under the original protocol (calibrate on train models) vs the original at 30 items
    r["match_method"] = None if r["ours_own_fit_train"] is None else bool(abs(r["ours_own_fit_train"][k30]["mae"] - ref["mean"]) <= tol)
    rows[b] = r

done = {b: r for b, r in rows.items() if "missing" not in r}
env_ok = bool(done) and all(r["env_ok"] for r in done.values())
methods = [r["match_method"] for r in done.values() if r["match_method"] is not None]
if not env_ok or not methods:
    status = "blocked"
elif all(methods):
    status = "reproduced"
elif any(methods) or all(r["match_components"] for r in done.values()):
    status = "partial"
else:
    status = "mismatch"
write_json(HERE / "result.json", {"method": "atlas", "status": status, "env_ok": env_ok, "rows": rows})

f = lambda d: f"{d['mean']:.4f}±{d['sd']:.4f}"
g = lambda row, k: "-" if row is None else f"{row[k]['mae']:.4f} / {row[k]['tau']:.3f}"
lines = [
    f"# ATLAS: {status}",
    "",
    f"env_ok={env_ok}: replaying 04_pirt_accuracy.r on the released selections reproduces summary_pirt_mae_sd_se.csv within {ENV_TOL}.",
    "MAE / Kendall tau vs actual accuracy over all test items, 30 items per model unless noted.",
    "",
    "| benchmark | env_ok | transcription_ok | orig released se0.3 | orig transcribed fixed30 | ours, orig params | ours, own fit on train | ours, fit on test (benchmark use) | tol | match_components | match_method |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for b, r in rows.items():
    if "missing" in r:
        lines.append(f"| {b} | missing {', '.join(r['missing'])} |")
        continue
    k = str(FIXED_K)
    rel3 = r["released"]["0.3"]
    lines.append(
        f"| {b} | {r['env_ok']} | {r['transcription_ok']} | {rel3['mae']:.4f} / {rel3['tau']:.3f} ({rel3['n_items_mean']:.1f} items) | "
        f"{f(r['orig_transcribed']['fixed30']['mae'])} | {g(r['ours_orig_params'], k)} | {g(r['ours_own_fit_train'], k)} | "
        f"{g(r['ours_full_test'], k)} | {r['tol']:.4f} | {r['match_components']} | {r['match_method']} |"
    )
lines += ["", "| benchmark | se | released MAE (printed) | orig transcribed MAE | ours EAP + p-IRT on released items, orig params | replay max dtheta | top-5 frac |", "|---|---|---|---|---|---|---|"]
for b, r in done.items():
    for se in SES:
        rl, e = r["released"][se], r["ours_estimator_on_released"][se]
        lines.append(f"| {b} | {se} | {rl['mae']:.5f} ({rl['printed_mae']:.5f}) | {f(r['orig_transcribed'][se]['mae'])} | "
                     f"{e['mae']:.4f} / {e['tau']:.3f} | {rl['replay_max_dtheta']:.1e} | {rl['replay_top5_frac']:.3f} |")
lines += ["", "| benchmark | jaccard ours(orig params) vs orig | orig seed0 vs seed1 | released vs transcribed | own-fit EM cycles / L-BFGS nit / n_params | own-fit spearman a / b / g |", "|---|---|---|---|---|---|"]
for b, r in done.items():
    o = r["ours_own_fit_train"]
    fit = "-" if o is None else f"{o['fit']['em_cycles']} / {o['fit']['nit']} / {o['fit']['n_params']}"
    sp = "-" if o is None else f"{o['params']['spearman_a']:.2f} / {o['params']['spearman_b']:.2f} / {o['params']['spearman_g']:.2f}"
    lines.append(f"| {b} | {r['ours_orig_params']['jaccard_vs_orig_fixed30']:.2f} | {r['jaccard_orig_seed0_vs_seed1']:.2f} | "
                 f"{r['jaccard_released03_vs_transcribed']:.2f} | {fit} | {sp} |")
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
