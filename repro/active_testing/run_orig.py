# original active testing on Fig. 3(a) (GP model / GP surrogate / GP prior data), loop transcribed from orig/main.py:41-105
import os
import sys
import time
import types
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIG = HERE / "orig"
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ORIG))
from common import env_snapshot, write_json

SMOKE = os.environ.get("SMOKE") == "1"
# paper: 5000 runs (conf/paper/SyntheticGPGP.yaml)
N_RUNS = 100 if SMOKE else 5000
SEED0 = 0
WORKERS = int(os.environ.get("AT_WORKERS", os.cpu_count() or 1))


def install_stubs():
    # torch models, keras datasets and hydra paths are only used by the image experiments
    tm = types.ModuleType("activetesting.models.torchmodels")
    tm.__all__ = ["RadialBNN", "TinyRadialBNN", "ResNet18", "WideResNet", "ResNet18Ensemble", "WideResNetEnsemble"]
    for name in tm.__all__:
        setattr(tm, name, type(name, (), {}))
    sys.modules["activetesting.models.torchmodels"] = tm
    tf = types.ModuleType("tensorflow")
    tf.keras = types.SimpleNamespace()
    sys.modules["tensorflow"] = tf
    hydra = types.ModuleType("hydra")
    hydra.utils = types.SimpleNamespace(get_original_cwd=os.getcwd)
    sys.modules["hydra"] = hydra
    # removed in numpy 1.24, used by datasets.py:122 and loss.py:46
    np.int = int
    np.float = float


install_stubs()
from omegaconf import OmegaConf
from activetesting.experiment import Experiment
from activetesting.models import make_efficient
from activetesting.utils import maps

base = OmegaConf.load(ORIG / "conf" / "config.yaml")
paper = OmegaConf.load(ORIG / "conf" / "paper" / "SyntheticGPGP.yaml")
base.pop("defaults")
base.pop("hydra", None)
paper.pop("hydra", None)
CFG = OmegaConf.merge(base, paper)
CFG.acquisition.animate = False
CFG.acquisition_functions = None

STATIC = {"lazy": True, "lazy_schedule": []}
# (name, acquisition class, surrogate config override)
ACQS = [
    ("iid", "RandomAcquisition", None),
    ("at", "GPSurrogateAcquisitionMSE", None),
    ("at_static", "GPSurrogateAcquisitionMSE", STATIC),
    ("opt", "TrueLossAcquisition", None),
]


def one_run(run):
    np.random.seed(SEED0 + run)
    dataset = maps.dataset[CFG.dataset.name](CFG.dataset, CFG.model)
    model = maps.model[CFG.model.name](CFG.model)
    model.fit(*dataset.train_data)
    if CFG.model.get("efficient", False):
        model = make_efficient(model, dataset)
    out = {}
    for a, (name, acq, override) in enumerate(ACQS):
        np.random.seed((SEED0 + run) * 100 + a + 1)
        acq_cfg = None if override is None else OmegaConf.merge(model.cfg, override)
        exp = Experiment(run, CFG, dataset, model, acq, acq_cfg)
        if name == "at_static":
            ti = dataset.test_idxs
            out["q_static"] = np.asarray(exp.acquisition.expected_loss(dataset.x[ti], ti), dtype=float)
        pmf_idx = []
        i = 0
        while not exp.finished:
            i += 1
            _, p = exp.step(i)
            pmf_idx.append(int(p))
        re = exp.risk_estimators
        out[name] = {
            "lure": np.asarray(re["FancyUnbiasedRiskEstimator"].risks, dtype=float),
            "iid": np.asarray(re["BiasedRiskEstimator"].risks, dtype=float),
            "weights": np.asarray(exp.acquisition.weights, dtype=float),
            "pmf_idx": np.asarray(pmf_idx),
        }
        if a == 0:
            out["true_loss_vals"] = np.asarray(re["TrueRiskEstimator"].true_loss_vals, dtype=float).ravel()
            out["true_risk"] = float(re["TrueRiskEstimator"].true_loss)
        dataset.restart()
    return out


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    with Pool(WORKERS) as pool:
        runs = pool.map(one_run, range(N_RUNS), chunksize=max(1, N_RUNS // (4 * WORKERS)))
    seconds = time.perf_counter() - t0
    arrays = {"true_risk": np.array([r["true_risk"] for r in runs]),
              "true_loss_vals": np.stack([r["true_loss_vals"] for r in runs]),
              "q_static": np.stack([r["q_static"] for r in runs])}
    for name, *_ in ACQS:
        for k in ["lure", "iid", "weights", "pmf_idx"]:
            arrays[f"{name}_{k}"] = np.stack([r[name][k] for r in runs])
    np.savez_compressed(WORK / "orig.npz", **arrays)
    n_test = arrays["true_loss_vals"].shape[1]
    print(f"orig: {N_RUNS} runs, {n_test} test points, {seconds:.0f}s", flush=True)
    for name, *_ in ACQS:
        err = arrays[f"{name}_lure"] - arrays["true_risk"][:, None]
        print(f"orig {name:10s} lure sd@5={err[:, 4].std():.3e} sd@40={err[:, 39].std():.3e}", flush=True)
    write_json(WORK / "orig.json", {"n_runs": N_RUNS, "n_test": int(n_test), "seed0": SEED0, "seconds": seconds,
                                     "cfg": OmegaConf.to_container(CFG), "env": env_snapshot(HERE)})
