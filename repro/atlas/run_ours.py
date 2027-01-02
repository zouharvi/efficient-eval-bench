import argparse
import sys
import time

import numpy as np
import scipy.optimize
from scipy.stats import spearmanr

from atlas_data import FIXED_K, HERE, SES, WORK, load, read_matrix, released_selection

sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
from efficient_eval_bench.methods import atlas as atlas_mod
from efficient_eval_bench.methods import model_estimate

args = argparse.ArgumentParser()
args.add_argument("benchmark")
# our 3PL fit on the original's training models (match_method); slow for hellaswag (19M cells)
args.add_argument("--own-fit", action="store_true")
args = args.parse_args()

# record what L-BFGS-B did inside _fit_3pl_irt (it imports minimize at call time; one call per EM M-step)
FITS = []
_minimize = scipy.optimize.minimize


def recording_minimize(*a, **kw):
    t0 = time.perf_counter()
    res = _minimize(*a, **kw)
    f0 = a[0](a[1])
    FITS.append({"nit": int(res.nit), "nfev": int(res.nfev), "n_params": int(len(res.x)), "message": str(res.message),
                 "fun": float(res.fun), "fun_x0": float(f0[0] if isinstance(f0, tuple) else f0), "seconds": time.perf_counter() - t0})
    return res


scipy.optimize.minimize = recording_minimize

_fit_3pl_irt, _pirt_predict, _eap = atlas_mod._fit_3pl_irt, atlas_mod._pirt_predict, atlas_mod._eap

# atlas_budgets returns predictions only; record the administered items it passes to _pirt_predict
CALLS = []


def recording_predict(a, b, g, items, y, theta):
    CALLS.append([int(i) for i in items])
    return _pirt_predict(a, b, g, items, y, theta)


atlas_mod._pirt_predict = recording_predict


def fit_summary():
    # EM: one L-BFGS-B M-step per cycle
    return {"em_cycles": len(FITS), "nit": sum(f["nit"] for f in FITS), "nfev": sum(f["nfev"] for f in FITS),
            "n_params": FITS[0]["n_params"], "fun_first": FITS[0]["fun_x0"], "fun_last": FITS[-1]["fun"],
            "seconds": sum(f["seconds"] for f in FITS)}


def to_data(R_bank):
    models = [f"m{i}" for i in range(R_bank.shape[0])]
    data = []
    for col in R_bank.T:
        scores = dict(zip(models, col.tolist()))
        data.append({"scores": scores, "scores_metrics": {m: {"resp": v} for m, v in scores.items()}, "cost": 1.0})
    return data


def run_atlas(data, n_models, ks, params=None):
    atlas_mod._fit_3pl_irt = (lambda Y: tuple(p.copy() for p in params)) if params is not None else _fit_3pl_irt
    CALLS.clear()
    t0 = time.perf_counter()
    out = atlas_mod.atlas_budgets(data, [k * n_models for k in ks], seed=0)
    res = {"seconds": time.perf_counter() - t0}
    for j, k in enumerate(ks):
        res[str(k)] = {
            "estimate": [model_estimate(out[j][f"m{i}"]) for i in range(n_models)],
            "items": CALLS[j * n_models:(j + 1) * n_models],
        }
    return res


def fit_report(a, b, g, D):
    return {
        "spearman_a": float(spearmanr(a, D["a"])[0]),
        "spearman_b": float(spearmanr(b, D["b"])[0]),
        "spearman_g": float(spearmanr(g, D["c"])[0]),
        "a_range": [float(np.min(a)), float(np.max(a))],
        "b_range": [float(np.min(b)), float(np.max(b))],
    }


b = args.benchmark
D = load(b)
names, R, pos = D["names"], D["R"], D["pos"]
R_bank = R[:, pos]
n = len(names)
ids_index = {i: j for j, i in enumerate(D["ids"])}

sels = {se: [released_selection(b, se, nm, ids_index) for nm in names] for se in SES}
k_mean = int(round(np.mean([len(s["items"]) for s in sels["0.1"] if s is not None])))
ks = sorted({FIXED_K, k_mean})
print(f"ours {b}: {n} models, {len(pos)} bank items, ks={ks}", flush=True)

out = {"benchmark": b, "names": names, "ks": ks, "truth_bank": R_bank.mean(axis=1).tolist()}

# estimator only: our EAP + p-IRT on the R run's released selections with the original (a, b, g)
est = {}
for se in SES:
    vals = []
    for s in sels[se]:
        if s is None:
            vals.append(None)
            continue
        items, y = np.array(s["items"]), np.array(s["score"])
        vals.append(float(np.mean(_pirt_predict(D["a"], D["b"], D["c"], items, y, _eap(items, y, D["a"], D["b"], D["c"])))))
    est[se] = {"params": vals}
out["estimator_on_released"] = est

data = to_data(R_bank)
# our selection + estimator with the original's calibrated item parameters
out["orig_params"] = run_atlas(data, n, ks, params=(D["a"], D["b"], D["c"]))
print(f"ours {b} orig_params done ({out['orig_params']['seconds']:.0f}s)", flush=True)

# the method as the benchmark calls it: 3PL fitted on the same (test) models, metric = the response itself
FITS.clear()
CAP = []
atlas_mod._fit_3pl_irt = lambda Y: CAP.append(_fit_3pl_irt(Y)) or CAP[-1]
CALLS.clear()
t0 = time.perf_counter()
full = atlas_mod.atlas_budgets(data, [k * n for k in ks], seed=0)
out["full_test"] = {"seconds": time.perf_counter() - t0, "fit": fit_summary(), "params": fit_report(*CAP[-1], D)}
for j, k in enumerate(ks):
    out["full_test"][str(k)] = {"estimate": [model_estimate(full[j][f"m{i}"]) for i in range(n)], "items": CALLS[j * n:(j + 1) * n]}
print(f"ours {b} full_test done ({out['full_test']['seconds']:.0f}s) fit={out['full_test']['fit']}", flush=True)

if args.own_fit:
    # original protocol: calibrate on the training models, run the CAT on the test models
    _, tcols, Rt = read_matrix(WORK / "data" / f"gaussian_sampled_{b}_response_matrix_train_with_scores.csv")
    tcol_of = {c: j for j, c in enumerate(tcols)}
    tpos = np.array([tcol_of[i[1:] if i.startswith("X") else i] for i in D["ids"]])
    S = Rt[:, tpos]
    S = S[~np.isnan(S).any(axis=1)]
    Y = (S >= S.mean()).astype(float)  # same binarization as atlas.py:24-25
    FITS.clear()
    fitted = _fit_3pl_irt(Y)
    res = run_atlas(data, n, ks, params=fitted)
    res["fit"] = fit_summary()
    res["n_train_models"] = int(S.shape[0])
    res["params"] = fit_report(*fitted, D)
    out["own_fit_train"] = res
    print(f"ours {b} own_fit_train done fit={res['fit']}", flush=True)

out["env"] = env_snapshot(HERE)
write_json(WORK / f"ours_{b}.json", out)
