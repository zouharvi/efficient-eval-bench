# original mRMR+ / mRMR++ / Random (orig/benchpred) under the protocol of orig/method_runner.py
import os
import pickle
import random
import sys
import types
from multiprocessing import Pool
from pathlib import Path

import joblib
import joblib.numpy_pickle as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
ORIG = HERE / "orig"
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import env_snapshot, write_json

SMOKE = os.environ.get("SMOKE") == "1"

# the .jbl files are untrusted pickles; they hold only numpy arrays and lists of model names
_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("joblib.numpy_pickle", "NumpyArrayWrapper"),
}
_find_class = jnp.NumpyUnpickler.find_class


def _restricted(self, module, name):
    if (module, name) in _ALLOWED:
        return _find_class(self, module, name)
    raise pickle.UnpicklingError(f"blocked {module}.{name}")


jnp.NumpyUnpickler.find_class = _restricted

try:
    import torch  # noqa: F401
except ImportError:
    # benchpred.base only seeds torch; scipy's array-api helpers look up torch.Tensor once torch is in sys.modules
    torch = types.ModuleType("torch")
    torch.manual_seed = lambda s: None
    torch.Tensor = type("Tensor", (), {})
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda s: None)
    torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace())
    sys.modules["torch"] = torch

# register benchpred without its __init__, which imports every method (pyro, kmedoids, pygam, ...)
pkg = types.ModuleType("benchpred")
pkg.__path__ = [str(ORIG / "benchpred")]
sys.modules["benchpred"] = pkg
import benchpred.mrmr as mrmr
import benchpred.random as brandom

mrmr.tqdm = lambda it, *a, **k: it

# main.py DEFAULT_METHODS: mrmr5_MIQ_y (mRMR+), kmrmr5_MIQ_y (mRMR++), random_sampling (Random)
METHODS = {
    "mrmr_plus": mrmr.MRMR5Pred_MIQ_y,
    "mrmr_pp": mrmr._make_krr_variant(mrmr.MRMR5Pred_MIQ_y, degree=2),
    "random": brandom.RandomSampling,
}
# continuous data: paper's best is k=8 with the PCA-corrected KSG estimator (appendix F)
CONT_METHODS = {
    "mrmr_plus": mrmr.MRMR8Pred_MIQ_y,
    "mrmr_pp": mrmr._make_krr_variant(mrmr.MRMR8Pred_MIQ_y, degree=2),
}
DATASETS = ["ifeval", "openllm_math", "mmlu_pro", "arc_challenge", "bbh", "gpqa", "musr"]
SEEDS = list(range(5))
if SMOKE:
    DATASETS, SEEDS = ["arc_challenge", "ifeval"], [0, 1]
CORESET_PCT = 10
NUM_TRAIN = 30
SYNTH = {"n_models": 100, "n_items": 400, "coreset": 40, "seeds": [0, 1] if SMOKE else list(range(5))}


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def load_scores(name):
    # data_loader.OpenLLMLoader: no filtering, float32
    scores = joblib.load(ORIG / "data" / "scores" / f"{name}.jbl").astype(np.float32)
    return scores, scores.mean(axis=1)


def binned_split(num_models, true_acc, total_train, num_bins=10):
    # method_runner.py:208-265 transcribed; importing method_runner pulls in zarth_utils and every method
    min_acc, max_acc = float(true_acc.min()), float(true_acc.max())
    bin_edges = np.linspace(min_acc, max_acc + 1e-10, num_bins + 1)
    bin_ids = np.clip(np.digitize(true_acc, bin_edges) - 1, 0, num_bins - 1)
    bins = [[] for _ in range(num_bins)]
    for idx in range(num_models):
        bins[bin_ids[idx]].append(idx)
    for b in bins:
        np.random.shuffle(b)
    non_empty = [i for i in range(num_bins) if bins[i]]
    per_bin = total_train // len(non_empty)
    remainder = total_train - per_bin * len(non_empty)
    bonus = set(np.random.choice(len(non_empty), size=remainder, replace=False)) if remainder > 0 else set()
    quotas = {bi: min(per_bin + (1 if j in bonus else 0), len(bins[bi])) for j, bi in enumerate(non_empty)}
    allocated = sum(quotas.values())
    while allocated < total_train:
        expandable = [i for i in non_empty if quotas[i] < len(bins[i])]
        if not expandable:
            break
        deficit = total_train - allocated
        extra_per, extra_rem = deficit // len(expandable), deficit % len(expandable)
        bonus_exp = set(np.random.choice(len(expandable), size=extra_rem, replace=False)) if extra_rem > 0 else set()
        for j, bi in enumerate(expandable):
            quotas[bi] += min(extra_per + (1 if j in bonus_exp else 0), len(bins[bi]) - quotas[bi])
        allocated = sum(quotas.values())
    source = [i for bi in non_empty for i in bins[bi][: quotas[bi]]]
    chosen = set(source)
    return np.array(source), np.array([i for i in range(num_models) if i not in chosen])


def trial(cls, scores, source, target, coreset_size, seed):
    # method_runner.py:408-445
    set_random_seed(seed)
    m = cls()
    m.fit(source_full_scores=scores[source], coreset_size=coreset_size, seed=seed)
    c = np.asarray(m.get_coreset())
    return c, np.asarray(m.predict(scores[target][:, c]), float), np.asarray(m.predict(scores[source][:, c]), float)


def run_dataset(name):
    scores, true_acc = load_scores(name)
    np.save(WORK / f"scores_{name}.npy", scores)
    coreset_size = max(1, int(CORESET_PCT / 100.0 * scores.shape[1]))
    out = {k: [] for k in ["source", "target"]}
    summary = {"n_models": int(scores.shape[0]), "n_items": int(scores.shape[1]), "coreset": coreset_size}
    for seed in SEEDS:
        # method_runner.py:560-565: split drawn right after set_random_seed(seed)
        set_random_seed(seed)
        source, target = binned_split(len(scores), true_acc, NUM_TRAIN)
        out["source"].append(source)
        out["target"].append(target)
        for key, cls in METHODS.items():
            c, p_test, p_train = trial(cls, scores, source, target, coreset_size, seed)
            for suffix, v in [("coreset", c), ("pred_test", p_test), ("pred_train", p_train)]:
                out.setdefault(f"{key}_{suffix}", []).append(v)
            mae = float(np.abs(p_test - true_acc[target]).mean())
            print(f"orig {name:14s} seed={seed} {key:10s} MAE={mae:.4f}", flush=True)
    np.savez_compressed(WORK / f"orig_{name}.npz", **{k: np.stack(v) for k, v in out.items()})
    return name, summary


def notebook_check():
    # tutorial.ipynb cells 8 and 16: arc_challenge, 5%, M=30, seed 0, mrmr5_MIQ_y
    scores, true_acc = load_scores("arc_challenge")
    set_random_seed(0)
    source, target = binned_split(len(scores), true_acc, 30)
    c, p_test, _ = trial(METHODS["mrmr_plus"], scores, source, target, max(1, int(0.05 * scores.shape[1])), 0)
    res = p_test - true_acc[target]
    return {
        "coreset_size": int(len(c)),
        "coreset_first20": [int(i) for i in c[:20]],
        "mae": float(np.abs(res).mean()),
        "rmse": float(np.sqrt((res ** 2).mean())),
    }


def make_synth(seed):
    rng = np.random.default_rng(1000 + seed)
    n, q = SYNTH["n_models"], SYNTH["n_items"]
    theta = rng.normal(size=(n, 1)) + 0.5 * rng.normal(size=(n, 3)) @ rng.normal(size=(3, q)) / np.sqrt(3)
    a, b = rng.uniform(0.5, 2.0, q), rng.normal(size=q)
    s = 1 / (1 + np.exp(-a * (theta - b))) + 0.05 * rng.normal(size=(n, q))
    return np.clip(s, 0, 1).astype(np.float32)


def run_synth():
    out = {}
    for seed in SYNTH["seeds"]:
        s = make_synth(seed)
        set_random_seed(seed)
        perm = np.random.permutation(len(s))
        source, target = np.sort(perm[:NUM_TRAIN]), np.sort(perm[NUM_TRAIN:])
        out.setdefault("scores", []).append(s)
        out.setdefault("source", []).append(source)
        out.setdefault("target", []).append(target)
        for key, cls in CONT_METHODS.items():
            c, p_test, _ = trial(cls, s, source, target, SYNTH["coreset"], seed)
            out.setdefault(f"{key}_coreset", []).append(c)
            out.setdefault(f"{key}_pred_test", []).append(p_test)
            print(f"orig synth seed={seed} {key:10s} MAE={np.abs(p_test - s[target].mean(1)).mean():.4f}", flush=True)
    np.savez_compressed(WORK / "orig_synth.npz", **{k: np.stack(v) for k, v in out.items()})


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    nb = notebook_check()
    print(f"orig notebook check: {nb}", flush=True)
    run_synth()
    with Pool(min(os.cpu_count() or 1, len(DATASETS))) as pool:
        summaries = dict(pool.map(run_dataset, DATASETS, chunksize=1))
    write_json(WORK / "orig.json", {
        "datasets": summaries, "seeds": SEEDS, "coreset_pct": CORESET_PCT, "num_train_models": NUM_TRAIN,
        "notebook": nb, "synth": SYNTH, "smoke": SMOKE, "env": env_snapshot(HERE),
    })
