# the original ranker loop with the calibration swapped, to split the orig/ours gap into protocol, calibration and loop
#   orig_calib_temps: orig calibrate() on the evaluated models at the non-eval temps (ours' metric) instead of held-in models x 4 temps
#   ours_calib_temps: our calibration (transcribed from confident_rankings.py:39-50) on the same input
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
ORIG = HERE / "orig"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ORIG / "src"))
sys.path.insert(0, str(ORIG / "experiments"))
from common import write_json

import data_loader
import experiment
from calibration.difficulty import CalibrationResult
from config import ExperimentConfig
from experiment import run_dataset_experiment, summarize_results

data_loader.load_data = functools.lru_cache(maxsize=1)(data_loader.load_data)

orig = json.loads((WORK / "orig.json").read_text())
config = ExperimentConfig(**{k: v for k, v in orig["config"].items()})
EPS = 1e-3

current = {}
_run_adaptive_phase = experiment.run_adaptive_phase
_calibrate = experiment.calibrate


def run_adaptive_phase(dataset_name, holdout_models, held_in_models, seed, config):
    current.update(ds=dataset_name, models=holdout_models)
    return _run_adaptive_phase(dataset_name, holdout_models, held_in_models, seed, config)


OTHER_TEMPS = [t for t in config.calibration_temps if t != config.eval_temp]


def temps_scores():
    s = data_loader.get_calibration_scores(current["ds"], current["models"], OTHER_TEMPS)
    ids = sorted(set.intersection(*[set(v) for v in s.values()]))
    return s, ids


def orig_calib_temps(*a, **k):
    s, _ = temps_scores()
    lo, hi = data_loader.get_calibration_global_min_max(current["ds"], current["models"], OTHER_TEMPS)
    obs = data_loader.get_all_calibration_observations(current["ds"], current["models"], OTHER_TEMPS)
    return _calibrate(s, estimate_k=True, filter_negative=config.filter_negative_discrimination,
                      global_min_score=lo, global_max_score=hi, all_observations=obs)


def ours_calib_temps(*a, **k):
    s, ids = temps_scores()
    S = np.array([[s[m][i] for m in current["models"]] for i in ids], dtype=float)
    Y_cal = np.clip((S - S.min()) / max(S.max() - S.min(), 1e-12), EPS, 1 - EPS)
    b = -logit(np.clip(Y_cal.mean(axis=1), EPS, 1 - EPS))
    theta_cal = logit(np.clip(Y_cal.mean(axis=0), EPS, 1 - EPS))
    mu_cal = expit(theta_cal[None, :] - b[:, None])
    k_noise = max(float(np.sum((Y_cal - mu_cal) ** 2) / np.sum(mu_cal * (1 - mu_cal))), 1e-6)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.array([np.corrcoef(Y_cal[j], Y_cal.mean(axis=0))[0, 1] for j in range(len(ids))])
    pool = ~(np.nan_to_num(corr, nan=0.0) < 0)
    if not pool.any():
        pool[:] = True
    diffs = {i: float(b[j]) for j, i in enumerate(ids) if pool[j]}
    return CalibrationResult(difficulties=diffs, k=k_noise, discrimination=1 / np.sqrt(k_noise), abilities={}, n_filtered=int((~pool).sum()))


experiment.run_adaptive_phase = run_adaptive_phase
out = {"datasets": {}}
for name, fn in [("orig_calib_temps", orig_calib_temps), ("ours_calib_temps", ours_calib_temps)]:
    experiment.calibrate = fn
    for ds in orig["datasets"]:
        t0 = time.perf_counter()
        results = run_dataset_experiment(ds, config)
        summary = summarize_results(results)
        runs = [{"holdout_set": r.holdout_set, "seed": r.seed, "adaptive_tau": r.adaptive_tau, "adaptive_items": r.adaptive_items} for r in results]
        out["datasets"].setdefault(ds, {})[name] = {"summary": summary, "runs": runs}
        print(f"hybrid[{name}] {ds}: adaptive tau={summary['adaptive_tau_mean']:.3f} items={summary['adaptive_items_mean']:.0f} "
              f"a={summary['discrimination']:.2f} ({time.perf_counter() - t0:.0f}s)", flush=True)

write_json(WORK / "hybrid.json", out)
