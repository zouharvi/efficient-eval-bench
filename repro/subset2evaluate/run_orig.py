# original subset2evaluate, imported from orig/, on the README benchmark protocol and on synthetic matrices
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import scipy.stats

HERE = Path(__file__).resolve().parent
ORIG = HERE / "orig"
WORK = HERE / "work"
MTME = ORIG / "data" / "mt-metrics-eval-v2"
sys.path.insert(0, str(ORIG))
sys.path.append(str(HERE.parent))
from common import env_snapshot, write_json

import subset2evaluate.evaluate as s2e_eval
import subset2evaluate.select_subset
import subset2evaluate.utils

assert Path(subset2evaluate.__file__).resolve().is_relative_to(ORIG.resolve()), subset2evaluate.__file__

METHODS = ["metric_var", "metric_avg", "metric_cons"]
METRIC = "MetricX-23"
# README table rows were added in 3e18ad4 (Jan 2025); at that commit:
# PROPS = np.geomspace(0.05, 0.5, 10) (utils.py:4), correlation = Spearman (evaluate.py eval_subset_correlation),
# data = list(load_data_wmt_all(normalize=True).values())[:9] with min_items=500 (utils.py load_data_wmt_all)
PROPS_README = np.geomspace(0.05, 0.5, 10)
MIN_ITEMS = 500
N_DATASETS = 9
CANDIDATES = [("wmt23.sent", "en-de")] + [("wmt23", l) for l in ["cs-uk", "de-en", "en-cs", "en-de", "en-ja", "en-zh", "he-en", "ja-en", "zh-en"]]
CANDIDATES += [("wmt24", l) for l in ["cs-uk", "en-cs", "en-de", "en-es", "en-hi", "en-is", "en-ja", "en-ru", "en-uk", "en-zh", "ja-zh"]]
# human-score priority of the Jan 2025 loader; the current loader tries mqm first, so pass it explicitly
PROTOCOLS_2025 = ["esa", "da-sqm", "mqm", "wmt", "appraise", "wmt-raw", "wmt-appraise"]
BUDGETS_FRAC = np.linspace(0.1, 1.0, 10)
SYNTH_SEEDS = [0, 1, 2, 3, 4]


def spearman_2025(data_new, data_old):
    # eval_subset_correlation at 3e18ad4, transcribed (spearman; constant input -> 0)
    models = list(data_old[0]["scores"].keys())
    new = s2e_eval.get_model_absolute(data_new, metric="human")
    old = s2e_eval.get_model_absolute(data_old, metric="human")
    with warnings.catch_warnings(category=scipy.stats.ConstantInputWarning, action="error"):
        try:
            return float(scipy.stats.spearmanr([old[m] for m in models], [new[m] for m in models]).correlation)
        except scipy.stats.ConstantInputWarning:
            return 0.0


def evaluate_prefix(data_sorted, data_full, k):
    sub = data_sorted[:k]
    means = s2e_eval.get_model_absolute(sub, metric="human")
    return {
        "k": k,
        "items": sorted(int(x["i"]) for x in sub),
        "spearman": spearman_2025(sub, data_full),
        "kendall": float(s2e_eval.eval_subset_correlation(sub, data_full, metric="human")),
        "mae": float(s2e_eval.eval_subset_error(sub, data_full, metric="human")),
        "clusters": int(s2e_eval.eval_subset_clusters(sub, metric="human")),
        "means": {m: float(v) for m, v in means.items()},
    }


def load_2025(year, langs):
    proto = next((p for p in PROTOCOLS_2025 if (MTME / year / "human-scores" / f"{langs}.{p}.seg.score").exists()), None)
    if proto is None:
        return [], None
    data = subset2evaluate.utils.load_data_wmt(year=year, langs=langs, normalize=True, file_protocol=proto, zero_bad=True)
    return data, proto


def to_matrices(data):
    models = list(data[0]["scores"].keys())
    return {
        "models": models,
        "i": [int(x["i"]) for x in data],
        "human": [[x["scores"][m]["human"] for m in models] for x in data],
        "metric": [[x["scores"][m].get(METRIC) for m in models] for x in data],
    }


wmt, wmt_data, loaded = {}, {}, []
for year, langs in CANDIDATES:
    if len(loaded) == N_DATASETS:
        break
    name = f"{year}/{langs}"
    t0 = time.perf_counter()
    try:
        data, proto = load_2025(year, langs)
    except Exception:
        wmt[name] = {"error": "load: " + traceback.format_exc(limit=3)}
        print(f"orig {name}: load failed", flush=True)
        continue
    if len(data) <= MIN_ITEMS:
        wmt[name] = {"skipped": f"{len(data)} items <= {MIN_ITEMS}", "protocol": proto}
        print(f"orig {name}: skipped, {len(data)} items", flush=True)
        continue
    loaded.append(name)
    assert [x["i"] for x in data] == list(range(len(data)))
    r = {"protocol": proto, "n_items": len(data), "n_models": len(data[0]["scores"]), "load_seconds": time.perf_counter() - t0, "methods": {}}
    for method in METHODS:
        t0 = time.perf_counter()
        try:
            data_sorted = subset2evaluate.select_subset.basic(data, method=method, metric=METRIC)
        except Exception:
            r["methods"][method] = {"error": traceback.format_exc(limit=3)}
            print(f"orig {name} {method}: failed", flush=True)
            continue
        props = [evaluate_prefix(data_sorted, data, int(len(data) * p)) for p in PROPS_README]
        r["methods"][method] = {"order": [int(x["i"]) for x in data_sorted], "props": props, "seconds": time.perf_counter() - t0}
        if method == "metric_var" and name == "wmt23/en-zh":
            # README "Advanced Usage" example: eval_subset_correlation(data_new[:23], data_full)
            r["readme_example_top23_spearman"] = spearman_2025(data_sorted[:23], data)
        print(f"orig {name:18s} {method:11s} spearman={np.mean([p['spearman'] for p in props]):.4f} clusters={np.mean([p['clusters'] for p in props]):.2f}", flush=True)
    wmt[name] = r
    wmt_data[name] = to_matrices(data)


def synth(seed, ties, n_models=16, n_items=500):
    rs = np.random.RandomState(seed)
    ability = np.clip(rs.normal(0.7, 0.25, n_models), 0, 1)
    difficulty = rs.normal(0, 1, n_items)
    human = np.clip(ability[None, :] - 0.1 * difficulty[:, None] + rs.normal(0, 0.1, (n_items, n_models)), 0, 1)
    metric = np.clip(human + rs.normal(0, 0.05, human.shape), 0, 1)
    if ties:
        metric = np.round(metric * 4) / 4
    return human, metric


synth_res, synth_data = {}, {}
for ties in [False, True]:
    for seed in SYNTH_SEEDS:
        key = f"{'likert' if ties else 'cont'}_s{seed}"
        human, metric = synth(seed, ties)
        models = [f"m{j}" for j in range(human.shape[1])]
        data = [{"i": i, "scores": {m: {"human": float(h[j]), "metric": float(mt[j])} for j, m in enumerate(models)}} for i, (h, mt) in enumerate(zip(human, metric))]
        synth_data[key] = {"models": models, "human": human.tolist(), "metric": metric.tolist()}
        synth_res[key] = {}
        for method in METHODS:
            data_sorted = subset2evaluate.select_subset.basic(data, method=method, metric="metric")
            # orig protocol: top int(frac * N) items
            synth_res[key][method] = [evaluate_prefix(data_sorted, data, int(b * len(data))) for b in BUDGETS_FRAC]
        print(f"orig synth {key} done", flush=True)

write_json(WORK / "orig_data.json", {"wmt": wmt_data, "synth": synth_data})
write_json(WORK / "orig.json", {
    "loaded": loaded, "wmt": wmt, "synth": synth_res,
    "props_readme": PROPS_README.tolist(), "budgets_frac": BUDGETS_FRAC.tolist(), "metric": METRIC,
    "env": env_snapshot(HERE),
})
