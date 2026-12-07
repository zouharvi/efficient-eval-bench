# original TailoredBench pipeline (experiments/score_cc_set.py), one process per (dataset, run)
import os
import pickle
import sys
import time
import types
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIG = HERE / "orig"
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import env_snapshot, write_json

SMOKE = os.environ.get("SMOKE") == "1"
DATASETS = os.environ.get("TB_DATASETS", "gsm8k" if SMOKE else "gsm8k arc_challenge hellaswag").split()
RUNS = int(os.environ.get("TB_RUNS", 2 if SMOKE else 10))
WORKERS = int(os.environ.get("TB_WORKERS", os.cpu_count()))
# main.py defaults; point_counts + num_cc_set = 30 = N-set size ("inference count" of Table 1)
POINT_COUNTS, NUM_CC_SET, DISTANCE, MAX_DATASET_SIZE = 20, 10, "manhattan", 6000
# settings.py points hellaswag to gt_label_acl.npy, which is not in the repo; the released gt_label.npy is used
GT_FILE = {"arc_challenge": "gt_label.npy", "hellaswag": "gt_label.npy"}
FILES = {
    "gsm8k": ("source_model_alldata_acc_0.npy", "target_model_alldata_acc_0.npy"),
    "arc_challenge": ("source_model_alldata.npy", "target_model_alldata.npy"),
    "hellaswag": ("source_model_alldata.npy", "target_model_alldata.npy"),
}


def _np_reconstruct():
    core = getattr(np, "_core", None) or np.core
    return core.multiarray._reconstruct


class SafeUnpickler(pickle.Unpickler):
    # the released object arrays only need these three globals
    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"): _np_reconstruct(),
        ("numpy._core.multiarray", "_reconstruct"): _np_reconstruct(),
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return self.ALLOWED[(module, name)]


def safe_npy(path):
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        _, _, dtype = header(f)
        if dtype.hasobject:
            return SafeUnpickler(f).load()
    return np.load(path, allow_pickle=False)


def import_orig():
    sys.path.insert(0, str(ORIG / "scikit-learn-extra"))
    sys.path.insert(0, str(ORIG))
    # torch is only used for torch.cuda.device_count(); pandas only for excel output, which is never called here
    try:
        import torch  # noqa: F401
    except ImportError:
        sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 0))
    stub = types.ModuleType("utils.file_utils")
    stub.create_excel_with_sheets = stub.append_to_excel = lambda *a, **k: None
    sys.modules["utils.file_utils"] = stub
    import sklearn.utils.extmath as extmath
    if not hasattr(extmath, "stable_cumsum"):
        extmath.stable_cumsum = np.cumsum
    import experiments.score_cc_set as exp
    import models.prediction as pred
    return exp, pred


def prepare(ds):
    from data.data_processor import DataProcessor
    src_name, tgt_name = FILES[ds]
    src = safe_npy(ORIG / "BenchmarkDatasets" / ds / src_name)[:, :MAX_DATASET_SIZE]
    tgt = safe_npy(ORIG / "BenchmarkDatasets" / ds / tgt_name)[:, :MAX_DATASET_SIZE]
    dp = DataProcessor()
    gt = None
    if ds in GT_FILE:
        gt = safe_npy(ORIG / "BenchmarkDatasets" / ds / GT_FILE[ds])[:MAX_DATASET_SIZE]
        src_gold, tgt_gold = dp.compute_acc_data(src, gt), dp.compute_acc_data(tgt, gt)
    else:
        src_gold, tgt_gold = src.astype(np.float64), tgt.astype(np.float64)
    true = np.array(dp.get_dataset_specific_scores(ds, tgt_gold, tgt, gt), dtype=np.float64)
    np.savez(WORK / f"{ds}.npz", src_gold=src_gold, tgt_gold=tgt_gold, true=true)
    print(f"{ds}: {src_gold.shape[0]} source + {tgt_gold.shape[0]} target models x {src_gold.shape[1]} items, "
          f"mean true acc {true.mean():.3f}", flush=True)


def run_one(job):
    ds, run = job
    exp, pred = import_orig()
    from scipy.stats import kendalltau, pearsonr, spearmanr
    d = np.load(WORK / f"{ds}.npz")
    rec = {"nsets": [], "sources": {}}
    sel, avg, wrk, Clara = exp.score_cc_set_selection, exp.get_target_model_corrs_models, exp.worker, pred.CLARA

    def sel_rec(*a, **k):
        rec["gset"] = [int(i) for i in sel(*a, **k)]
        return rec["gset"]

    def avg_rec(*a, **k):
        rec["n_sources"] = int(avg(*a, **k))
        return rec["n_sources"]

    def worker_rec(args):
        rec["sources"].update({int(t): [int(s) for s in v] for t, v in args[1].items()})
        return wrk(args)

    class ClaraRec(Clara):
        def fit(self, X, cc_set=[], y=None):
            out = super().fit(X, cc_set, y)
            rec["nsets"].append([int(i) for i in self.medoid_indices_])
            return out

    exp.score_cc_set_selection, exp.get_target_model_corrs_models, exp.worker, pred.CLARA = sel_rec, avg_rec, worker_rec, ClaraRec
    args = types.SimpleNamespace(num_runs=1, num_processes=1, num_cc_set=NUM_CC_SET, distance=DISTANCE,
                                 corr_fn={"pearsonr": pearsonr, "kendalltau": kendalltau, "spearmanr": spearmanr})
    # CLARA has random_state=None, i.e. numpy's global RNG; joblib with n_jobs=1 runs in this process
    np.random.seed(run)
    t0 = time.perf_counter()
    corr, est = exp.score_dynamic_source_models_selection(
        d["src_gold"], d["tgt_gold"], d["src_gold"], d["tgt_gold"], POINT_COUNTS, d["true"], args, ds)
    out = {"dataset": ds, "run": run, "seconds": time.perf_counter() - t0, "estimates": [float(x) for x in est[0]],
           "mae": float(corr["MAE"][0]), "tau": float(corr["kendalltau"][0]), **rec}
    print(f"orig {ds} run={run} mae={out['mae']:.4f} tau={out['tau']:.4f} n_sources={rec['n_sources']} ({out['seconds']:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    import_orig()
    for ds in DATASETS:
        prepare(ds)
    jobs = [(ds, r) for ds in DATASETS for r in range(RUNS)]
    with get_context("spawn").Pool(min(WORKERS, len(jobs))) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    write_json(WORK / "orig.json", {
        "datasets": DATASETS, "runs": RUNS, "point_counts": POINT_COUNTS, "num_cc_set": NUM_CC_SET,
        "results": results, "env": env_snapshot(HERE),
    })
