# original duelnlg model-free dueling bandits (duelnlg/duelpy/experiments/experiments.py:run_single_algorithm)
# on (a) the WMT 15/16 human judgments and (b) a dense item x system environment calibrated to each dataset
import contextlib
import io
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
ORIG = HERE / "orig"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import env_snapshot, write_json
from shared import ALGOS, BASE_SEED, ENV_ALGOS, ENV_ITEMS, RUNS, SMOKE, WORKERS, LabelList, complexity, grid, selected_datasets, sim_steps


def numpy_compat():
    # removed aliases the original still uses: np.bool (beat_the_mean.py:237), np.NaN (experiments.py:52),
    # np.float128 in a type hint (rmed.py:79, missing on arm64)
    for name, val in [("bool", bool), ("NaN", np.nan), ("float128", np.longdouble)]:
        if name not in np.__dict__:
            setattr(np, name, val)


def import_orig():
    numpy_compat()
    sys.path.insert(0, str(ORIG))
    sys.path.insert(0, str(HERE))
    import duelnlg.duelpy.experiments.experiments as ex
    return ex


def prepare_real(csv):
    # labels and preference matrix of preprocess/prepare_data_wmt15_16.py:_prepare_data (lines 66-158); the system
    # texts it also stores are only used by the model-based algorithms and need the 1 GB submitted-data archives
    df = pd.read_csv(csv)
    names = [i.replace(".txt", "") for i in np.unique(np.concatenate([df["system1Id"].unique(), df["system2Id"].unique()]))]
    idx = {n: i for i, n in enumerate(names)}
    k = len(names)
    samples = {}
    for i in range(k):
        samples[(i, i)] = [{"label": 0.5}]
        for j in range(i + 1, k):
            samples[(i, j)], samples[(j, i)] = [], []
    count = np.zeros([k, k], dtype=np.float32)
    s1 = df["system1Id"].str.replace(".txt", "").map(idx).to_numpy()
    s2 = df["system2Id"].str.replace(".txt", "").map(idx).to_numpy()
    r1, r2 = df["system1rank"].to_numpy(), df["system2rank"].to_numpy()
    labels = np.where(r1 < r2, 1.0, np.where(r2 < r1, 0.0, 0.5))
    for a, b, lab in zip(s1, s2, labels):
        samples[(a, b)].append({"label": float(lab)})
        count[a, b] += lab
        samples[(b, a)].append({"label": float(1 - lab)})
        count[b, a] += 1 - lab
    total = count + count.T
    total[range(k), range(k)] = 1
    pref = count / total
    np.fill_diagonal(pref, 0.5)
    return {"arms": list(range(k)), "samples": samples, "preference_matrix": pref, "idx_to_arm": dict(enumerate(names)),
            "count_matrix": count, "total_samples": len(df)}, float(np.mean(labels == 0.5))


def btl_fit(count, iters=5000):
    # Hunter's MM for Bradley-Terry on the win counts (ties count half, as in count_matrix)
    n = count + count.T
    w = count.sum(axis=1)
    p = np.ones(len(w))
    for _ in range(iters):
        denom = (n / (p[:, None] + p[None, :])).sum(axis=1)
        p_new = w / denom
        p_new /= np.exp(np.mean(np.log(p_new)))
        if np.max(np.abs(p_new - p)) < 1e-12:
            break
        p = p_new
    return np.log(p_new)


def pref_of(y):
    gt = (y[:, None, :] > y[None, :, :]).mean(axis=2)
    eq = (y[:, None, :] == y[None, :, :]).mean(axis=2)
    p = gt + 0.5 * eq
    np.fill_diagonal(p, 0.5)
    return p


def dense_env(theta, tie_rate, pref_real, n_pairs, seed=0):
    # y[m, t] = a * theta_m + Gumbel, floored at width w: P(y_i > y_j) = sigmoid(a (theta_i - theta_j)) before ties.
    # w matches the judgments' tie rate, a undoes the shrinkage towards 0.5 that the ties add (fit on P weighted by pair counts)
    rng = np.random.default_rng(seed)
    g = rng.gumbel(size=(len(theta), ENV_ITEMS))
    iu = np.triu_indices(len(theta), 1)

    def floored(a):
        y = a * theta[:, None] + g
        lo, hi = 1e-6, 50.0
        for _ in range(50):
            w = (lo + hi) / 2
            q = np.floor(y / w)
            lo, hi = (w, hi) if np.mean(q[iu[0]] == q[iu[1]]) < tie_rate else (lo, w)
        return np.floor(y / ((lo + hi) / 2)).astype(np.float32), (lo + hi) / 2

    best = None
    for a in np.linspace(0.5, 4.0, 36):
        y, w = floored(a)
        err = float(np.sum(n_pairs * (pref_of(y) - pref_real) ** 2) / np.sum(n_pairs))
        if best is None or err < best[0]:
            best = (err, a, y, w)
    return best[2], {"scale": float(best[1]), "width": float(best[3]), "weighted_mse": best[0]}


def env_pkl(y):
    k = y.shape[0]
    rows = [np.ascontiguousarray(y[i]) for i in range(k)]
    samples = {(i, j): ([{"label": 0.5}] if i == j else LabelList(rows[i], rows[j])) for i in range(k) for j in range(k)}
    count = np.zeros([k, k], dtype=np.float32)
    for i in range(k):
        for j in range(k):
            if i != j:
                count[i, j] = np.sum(rows[i] > rows[j]) + 0.5 * np.sum(rows[i] == rows[j])
    total = count + count.T
    total[range(k), range(k)] = 1
    pref = count / total
    np.fill_diagonal(pref, 0.5)
    return {"arms": list(range(k)), "samples": samples, "preference_matrix": pref, "idx_to_arm": {i: f"s{i}" for i in range(k)},
            "count_matrix": count, "total_samples": int(k * (k - 1) / 2 * y.shape[1])}


def one_run(pkl_path, algo, horizon, steps, run_id, xs):
    ex = import_orig()
    params = dict(ALGOS[algo], time_horizon=horizon)
    with contextlib.redirect_stdout(io.StringIO()):
        df = ex.run_single_algorithm(BASE_SEED + run_id, Path(pkl_path).stem, {"feedback": "nlg", "num_steps": steps, "filename": str(pkl_path)},
                                     algo, params, "default", {"model": "Default"}, run_id)
    sc = df["sample_complexity"].to_numpy()
    acc = df["prediction_accuracy"].to_numpy()
    # exact input of experiments.py:summary (groupby sample_complexity, mean over all rows of all runs)
    sums = np.bincount(sc, weights=acc, minlength=steps + 1)
    cnts = np.bincount(sc, minlength=steps + 1)
    # accuracy after n annotations on the common grid: last step with sample_complexity <= n
    pos = np.searchsorted(sc, xs, side="right") - 1
    on_grid = np.where(pos >= 0, acc[np.maximum(pos, 0)], 0).astype(bool)
    return sums, cnts, on_grid, float(df["wall_clock"].iloc[-1])


def run_algo(pkl_path, algo, horizon, steps, xs):
    t0 = time.perf_counter()
    out = Parallel(n_jobs=WORKERS)(delayed(one_run)(pkl_path, algo, horizon, steps, r, xs) for r in range(RUNS))
    sums = sum(o[0] for o in out)
    cnts = sum(o[1] for o in out)
    present = cnts > 0
    sc_vals = np.nonzero(present)[0]
    mean_acc = sums[present] / cnts[present]
    ex = import_orig()
    orig_c = ex.min_sample_complexity(mean_acc > 1 - 0.05, sample_complexity=sc_vals)
    ours_c = complexity(mean_acc, sc_vals)
    assert orig_c == ours_c, (orig_c, ours_c)
    on_grid = np.stack([o[2] for o in out])
    return {
        "annotation_complexity": None if orig_c is None else int(orig_c),
        "grid_complexity": complexity(on_grid.mean(axis=0), xs),
        "final_accuracy": float(on_grid[:, -1].mean()),
        "seconds": time.perf_counter() - t0,
    }, on_grid


def summary_check(pkl_path):
    # experiments.py:summary on the concatenated per-step frames, vs the bincount reduction above
    ex = import_orig()
    frames = []
    for r in range(3):
        with contextlib.redirect_stdout(io.StringIO()):
            frames.append(ex.run_single_algorithm(BASE_SEED + r, "check", {"feedback": "nlg", "num_steps": 3000, "filename": str(pkl_path)},
                                                  "RMED", dict(ALGOS["RMED"]), "default", {"model": "Default"}, r))
    # pandas < 2 silently dropped the string columns in groupby().mean() (experiments.py:280)
    gb = pd.core.groupby.DataFrameGroupBy
    mean = gb.mean
    gb.mean = lambda self, numeric_only=True, **kw: mean(self, numeric_only=numeric_only, **kw)
    try:
        s = ex.summary(pd.concat(frames), pure_exploration=False)["annotation_complexity"]
    finally:
        gb.mean = mean
    sums = sum(np.bincount(f["sample_complexity"], weights=f["prediction_accuracy"], minlength=3001) for f in frames)
    cnts = sum(np.bincount(f["sample_complexity"], minlength=3001) for f in frames)
    pr = cnts > 0
    return s == complexity(sums[pr] / cnts[pr], np.nonzero(pr)[0])


def main():
    import_orig()
    from duelnlg.duelpy.stats.preference_matrix import PreferenceMatrix

    datasets = selected_datasets()
    algos = ENV_ALGOS if SMOKE else list(ALGOS)
    results, grids, envs = {}, {}, {}
    for name, (csv, horizon, _) in datasets.items():
        steps = sim_steps(name)
        horizon = min(horizon, steps) if SMOKE else horizon
        real, tie_rate = prepare_real(HERE / "data" / csv)
        k = len(real["arms"])
        xs = grid(k, steps)
        real_path = WORK / "real" / f"{name}.pkl"
        real_path.parent.mkdir(parents=True, exist_ok=True)
        with open(real_path, "wb") as f:
            pickle.dump(real, f)

        theta = btl_fit(real["count_matrix"].astype(float))
        y, fit = dense_env(theta, tie_rate, real["preference_matrix"], real["count_matrix"] + real["count_matrix"].T)
        env = env_pkl(y)
        env_path = WORK / "env" / f"{name}.pkl"
        env_path.parent.mkdir(parents=True, exist_ok=True)
        with open(env_path, "wb") as f:
            pickle.dump(env, f)
        np.save(WORK / "env" / f"{name}.npy", y)

        pm_real, pm_env = PreferenceMatrix(real["preference_matrix"]), PreferenceMatrix(env["preference_matrix"])
        win = lambda pm: np.where(pm.get_normalized_copeland_scores() == pm.get_normalized_copeland_scores().max())[0].tolist()
        envs[name] = {
            "n_systems": k, "n_judgments": real["total_samples"], "tie_rate": tie_rate, "env_fit": fit,
            "env_items": int(y.shape[1]), "theta": theta.tolist(), "steps": steps, "time_horizon": horizon, "grid": xs.tolist(),
            "real_copeland_winners": win(pm_real), "env_copeland_winners": win(pm_env),
            "env_mean_winner": int(np.argmax(y.mean(axis=1))), "real_condorcet": pm_real.get_condorcet_winner(),
            "env_condorcet": pm_env.get_condorcet_winner(),
            "env_pref_max_abs_diff": float(np.max(np.abs(env["preference_matrix"] - real["preference_matrix"]))),
        }
        print(f"{name}: {k} systems, {real['total_samples']} judgments, ties {tie_rate:.3f}; copeland real {envs[name]['real_copeland_winners']} "
              f"env {envs[name]['env_copeland_winners']}, max |P_env - P_real| {envs[name]['env_pref_max_abs_diff']:.3f}", flush=True)

        for setting, path, algo_list in [("real", real_path, algos), ("env", env_path, ENV_ALGOS)]:
            for algo in algo_list:
                r, g = run_algo(path, algo, horizon, steps, xs)
                results.setdefault(setting, {}).setdefault(name, {})[algo] = r
                grids[f"{setting}/{name}/{algo}"] = g
                print(f"orig {setting:4s} {name} {algo:8s} complexity={r['annotation_complexity']} grid={r['grid_complexity']} "
                      f"final_acc={r['final_accuracy']:.3f} ({r['seconds']:.0f}s)", flush=True)

    first = next(iter(datasets))
    check = summary_check(WORK / "real" / f"{first}.pkl")
    np.savez_compressed(WORK / "orig_grids.npz", **grids)
    write_json(WORK / "orig.json", {"runs": RUNS, "smoke": SMOKE, "envs": envs, "results": results, "summary_transcription_ok": bool(check),
                                    "env": env_snapshot(HERE)})


if __name__ == "__main__":
    main()
