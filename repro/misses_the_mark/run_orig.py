# original AIPW and Random-Sampling (imported from orig/benchpred) under the protocol of orig/main.py
import os
import sys
import types
from multiprocessing import Pool
from pathlib import Path

import joblib as jbl
import numpy as np

HERE = Path(__file__).resolve().parent
ORIG = HERE / "orig"
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import env_snapshot, write_json

try:
    import torch  # noqa: F401
except ImportError:
    # base.set_random_seed only seeds torch; AIPW and Random-Sampling never use it
    torch = types.ModuleType("torch")
    torch.manual_seed = lambda s: None
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda s: None)
    torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace())
    sys.modules["torch"] = torch

# register benchpred without running its __init__, which imports every method (py_irt, pyro, kmedoids, ...)
pkg = types.ModuleType("benchpred")
pkg.__path__ = [str(ORIG / "benchpred")]
sys.modules["benchpred"] = pkg
from benchpred.aipw import AIPWPred
from benchpred.random import RandomSampling

# the 19 benchmarks averaged in Table 1 of the paper (data_utils.all_datasets)
DATASETS = [
    "commonsense", "gsm", "legalbench", "math", "med_qa", "mmlu",
    "mrpc", "rte", "sst2", "mnli", "qnli",
    "ifeval", "openllm_math", "mmlu_pro", "arc_challenge", "bbh", "gpqa", "musr",
    "imagenet",
]
SPLITS = ["interpolation", "extrapolation"]
CORESET = 50
SEEDS = list(range(100))


def get_scores(name):
    # orig/data_utils.py:74-88 transcribed; importing data_utils pulls in datasets/requests/zarth_utils
    scores = jbl.load(ORIG / "data" / "scores" / f"{name}.jbl")
    if name == "imagenet":
        scores = scores[scores.mean(-1) > 0.3]
    scores = scores.astype(np.float32)
    assert len(np.unique(scores)) == 2
    return scores[scores.mean(-1) > 1e-8]


def split_models(full, split, seed):
    # orig/main.py:35-46
    num_model = full.shape[0]
    np.random.seed(seed)
    if split == "interpolation":
        target = list(np.random.permutation(num_model)[: int(0.25 * num_model)])
        source = [i for i in range(num_model) if i not in target]
    else:
        order = np.argsort(full.mean(-1))
        source = order[: int(0.5 * num_model)]
        target = order[-int(0.3 * num_model):]
    return np.array(source), np.array(target)


def run_dataset(name):
    full = get_scores(name)
    np.save(WORK / f"scores_{name}.npy", full)
    out, summary = {}, {"n_models": int(full.shape[0]), "n_items": int(full.shape[1])}
    for split in SPLITS:
        rows = {k: [] for k in ["source", "target", "coreset", "real", "aipw", "random"]}
        for seed in SEEDS:
            source, target = split_models(full, split, seed)
            real = full[target].mean(-1)
            # orig/main.py:66-79, per method: fit on source models, predict from target models' coreset scores
            preds = {}
            for key, cls in [("aipw", AIPWPred), ("random", RandomSampling)]:
                m = cls().fit(source_full_scores=full[source], coreset_size=CORESET, seed=seed)
                preds[key] = m.predict(full[:, m.get_coreset()][target])
                coreset = np.asarray(m.get_coreset())
            rows["source"].append(source)
            rows["target"].append(target)
            rows["coreset"].append(coreset)
            rows["real"].append(real)
            rows["aipw"].append(np.asarray(preds["aipw"], dtype=float))
            rows["random"].append(np.asarray(preds["random"], dtype=float))
        for k, v in rows.items():
            out[f"{split}_{k}"] = np.stack(v)
        gaps = {k: np.abs(out[f"{split}_{k}"] - out[f"{split}_real"]).mean(axis=1) for k in ["aipw", "random"]}
        summary[split] = {f"{k}_gap_mean": float(g.mean()) for k, g in gaps.items()}
        summary[split]["n_source"] = int(out[f"{split}_source"].shape[1])
        summary[split]["n_target"] = int(out[f"{split}_target"].shape[1])
        print(f"orig {name:14s} {split:13s} " + " ".join(f"{k}={v}" for k, v in summary[split].items()), flush=True)
    np.savez_compressed(WORK / f"orig_{name}.npz", **out)
    return name, summary


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    with Pool(min(os.cpu_count() or 1, len(DATASETS))) as pool:
        summaries = dict(pool.map(run_dataset, DATASETS))
    write_json(WORK / "orig.json", {"datasets": summaries, "seeds": SEEDS, "coreset": CORESET, "env": env_snapshot(HERE)})
