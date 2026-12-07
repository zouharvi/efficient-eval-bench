# original ATLAS pipeline (R: catR 3.17 + scripts), transcribed to numpy because R is not part of the environment:
#   eap / info:           catR R/eapEst.R, R/integrate.catR.R, R/Pi.R, R/Ii.R (defaults D=1, N(0,1), 33 points on [-4, 4])
#   sem:                  catR R/semTheta.R:80-87; 03_atlas_cat.r:211 calls semTheta without method=, so the SE is the
#                         default "BM" one, 1/sqrt(info + 1) at the EAP estimate, not the posterior SD
#   select:               catR R/nextItem.R:60-73 (criterion="MFI", randomesque=5)
#   run_cat:              orig/scripts/03_atlas_cat.r:142-236, called with min_items=30, max_items=500 (:369-380)
#   pirt:                 orig/scripts/04_pirt_accuracy.r:61-130
# The transcription is validated against the R run's released per-step theta/se and item choices (`replay`).
import sys
import time

import numpy as np

from atlas_data import BENCHMARKS, FIXED_K, HERE, SES, WORK, extract, load, released_selection, released_summary

sys.path.insert(0, str(HERE.parent))
from common import env_snapshot, write_json

SEEDS = [0, 1, 2, 3, 4]
MIN_ITEMS, MAX_ITEMS, RANDOMESQUE = 30, 500, 5
X = np.linspace(-4.0, 4.0, 33)
PRIOR = np.exp(-0.5 * X**2) / np.sqrt(2 * np.pi)


def p4(th, a, b, c, d):
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp(np.multiply.outer(th, a) - a * b) if np.ndim(th) else np.exp(a * (th - b))
        P = c + (d - c) * e / (1 + e)
    P = np.where(P == 0, 1e-10, P)
    P = np.where(P == 1, 1 - 1e-10, P)
    return P, e


def info(th, a, b, c, d):
    P, e = p4(th, a, b, c, d)
    with np.errstate(over="ignore", invalid="ignore"):
        dP = a * e * (d - c) / (1 + e) ** 2
        return dP**2 / (P * (1 - P))


def trap(y):
    return float(np.sum((X[1:] - X[:-1]) * (y[1:] + y[:-1]) / 2))


def posterior(items, x, bank):
    a, b, c, d = (v[items] for v in bank)
    P, _ = p4(X, a, b, c, d)
    return PRIOR * np.prod(P**x * (1 - P) ** (1 - x), axis=1)


def eap(items, x, bank):
    w = posterior(items, x, bank)
    th = trap(X * w) / trap(w)
    return th, sem(th, items, bank)


def sem(th, items, bank):
    a, b, c, d = (v[items] for v in bank)
    return float(1.0 / np.sqrt(np.sum(info(th, a, b, c, d)) + 1.0))


def top_info(th, out, bank):
    I = info(th, *bank)
    avail = np.ones(len(I), dtype=bool)
    avail[out] = False
    cand = np.flatnonzero(avail)
    order = cand[np.argsort(-I[cand], kind="stable")]
    return order[:RANDOMESQUE]


def first_item(bank, rng):
    b = bank[1]
    cand = np.flatnonzero(np.abs(b - 0.0) < 0.5)
    if len(cand) == 0:
        return int(np.argmin(np.abs(b)))
    if len(cand) == 1:
        # R's sample(x, 1) with a single number x samples from 1:x (03_atlas_cat.r:175)
        return int(rng.integers(1, cand[0] + 2)) - 1
    return int(rng.choice(cand))


def run_cat(resp, bank, rng, se_stop=0.1):
    items, x, thetas, ses = [], [], [], []
    th = 0.0
    for i in range(1, MAX_ITEMS + 1):
        if i == 1:
            nxt = first_item(bank, rng)
        else:
            nxt = int(rng.choice(top_info(th, items, bank)))
        items.append(nxt)
        x.append(resp[nxt])
        th, se = eap(np.array(items), np.array(x), bank)
        thetas.append(th)
        ses.append(se)
        if i >= MIN_ITEMS and se <= se_stop:
            break
    return items, x, thetas, ses


def stop_at(ses, se_stop):
    for i, s in enumerate(ses, 1):
        if i >= MIN_ITEMS and s <= se_stop:
            return i
    return len(ses)


def pirt(items, x, theta, bank):
    a, b, c, _ = bank
    unobs = np.setdiff1d(np.arange(len(a)), np.unique(items))
    with np.errstate(over="ignore"):
        p = c[unobs] + (1 - c[unobs]) / (1 + np.exp(-a[unobs] * (theta - b[unobs])))
    p = np.where(a[unobs] <= 0, c[unobs], p)
    n_all = len(a)
    avg_pred = float(p.mean()) if len(unobs) else 0.0
    return len(items) / n_all * float(np.mean(x)) + len(unobs) / n_all * avg_pred


def replay(sel, bank):
    # recompute the R run's per-step theta/se from its released (item, score) sequence, and check each
    # chosen item against our MFI top-5 at the previous theta
    items, x = np.array(sel["items"]), np.array(sel["score"])
    d_th, d_se, in_top = [], [], []
    for t in range(len(items)):
        th, se = eap(items[: t + 1], x[: t + 1], bank)
        d_th.append(abs(th - sel["theta"][t]))
        d_se.append(abs(se - sel["se"][t]))
        if t > 0:
            in_top.append(bool(items[t] in top_info(sel["theta"][t - 1], items[:t], bank)))
    first_ok = bool(abs(bank[1][items[0]]) < 0.5)
    return max(d_th), max(d_se), in_top, first_ok


def main(b):
    D = load(b)
    bank = (D["a"], D["b"], D["c"], D["u"])
    ids_index = {i: j for j, i in enumerate(D["ids"])}
    names, R, pos = D["names"], D["R"], D["pos"]
    summary = released_summary().get(b, {})

    released = {}
    for se in SES:
        pir, ab, rep = {}, [], {"max_dtheta": 0.0, "max_dse": 0.0, "top5": [], "first": []}
        sels = {}
        for k, name in enumerate(names):
            sel = released_selection(b, se, name, ids_index)
            if sel is None:
                continue
            sels[name] = sel
            pir[name] = pirt(sel["items"], sel["score"], sel["theta"][-1], bank)
            if name in D["actual"]:
                ab.append(abs(pir[name] - D["actual"][name]))
            dth, dse, top, first = replay(sel, bank)
            rep["max_dtheta"] = max(rep["max_dtheta"], dth)
            rep["max_dse"] = max(rep["max_dse"], dse)
            rep["top5"] += top
            rep["first"].append(first)
        released[se] = {
            "n_models": len(pir),
            "mae": float(np.mean(ab)),
            "printed_mae": summary.get(se, {}).get("mae"),
            "n_items_mean": float(np.mean([len(s["items"]) for s in sels.values()])),
            "replay_max_dtheta": rep["max_dtheta"],
            "replay_max_dse": rep["max_dse"],
            "replay_top5_frac": float(np.mean(rep["top5"])) if rep["top5"] else None,
            "replay_first_frac": float(np.mean(rep["first"])),
            "pirt": pir,
            "items": {n: s["items"] for n, s in sels.items()},
            "theta": {n: s["theta"][-1] for n, s in sels.items()},
        }
        print(f"orig {b} released se={se} mae={released[se]['mae']:.5f} printed={released[se]['printed_mae']} "
              f"replay dtheta={rep['max_dtheta']:.2e} top5={released[se]['replay_top5_frac']}", flush=True)

    actual_recomputed = {n: float(np.nanmean(R[k])) for k, n in enumerate(names)}
    max_actual_diff = max(abs(actual_recomputed[n] - D["actual"][n]) for n in names if n in D["actual"])

    runs = {}
    t0 = time.perf_counter()
    for seed in SEEDS:
        per = {}
        for k, name in enumerate(names):
            rng = np.random.default_rng([seed, k])
            items, x, thetas, ses = run_cat(R[k, pos], bank, rng, se_stop=0.1)
            r = {}
            # se 0.2/0.3 and fixed-30 runs are prefixes of the se 0.1 run (same rng stream, stopping rule only)
            for label, n in [("fixed30", FIXED_K)] + [(se, stop_at(ses, float(se))) for se in SES]:
                r[label] = {"items": items[:n], "theta": thetas[n - 1], "pirt": pirt(items[:n], x[:n], thetas[n - 1], bank)}
            per[name] = r
        runs[str(seed)] = per
        print(f"orig {b} transcribed seed={seed} done ({time.perf_counter() - t0:.0f}s)", flush=True)

    write_json(WORK / f"orig_{b}.json", {
        "benchmark": b,
        "n_models": len(names),
        "n_items_test": R.shape[1],
        "n_items_bank": len(D["ids"]),
        "max_actual_diff": max_actual_diff,
        "released": released,
        "transcribed": runs,
        "env": env_snapshot(HERE),
    })


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    extract()
    for b in sys.argv[1:] or BENCHMARKS:
        if b != "--extract-only":
            main(b)
