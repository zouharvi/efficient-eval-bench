# original SparseEval, imported from orig/SparseEval/methods at run time
# usage: run_orig.py prepare <dataset> | run_orig.py run <dataset>
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
DATA = HERE / "data"
METHODS = HERE / "orig" / "SparseEval" / "methods"
sys.path.insert(0, str(HERE.parent))
from common import env_snapshot, write_json

N_ANCHORS = 100
# hyperparameters of main() in gd_cluster_mlp.py / gd_cluster_linear.py (lines 269-273)
LR, EPOCHS, PATIENCE = 5e-4, 20000, 30
N_REP_OURS = 5

stage, ds = sys.argv[1], sys.argv[2]

# the .pt files are untrusted pickles; they hold only a tensor and a list of names, so weights_only works
_torch_load = torch.load
# they also hold numpy scalars, pickled as numpy.core.multiarray.scalar (numpy 1.x path, numpy._core in 2.x)
_np_scalar = getattr(np, "_core", getattr(np, "core", None)).multiarray.scalar
torch.serialization.add_safe_globals([
    (_np_scalar, "numpy.core.multiarray.scalar"),
    (_np_scalar, "numpy._core.multiarray.scalar"),
    np.dtype,
    *{type(np.dtype(t)) for t in (np.float16, np.float32, np.float64, np.int32, np.int64, np.bool_)},
])


def safe_load(*a, **k):
    k["weights_only"] = True
    return _torch_load(*a, **k)


torch.load = safe_load

if stage == "prepare":
    pt = torch.load(DATA / f"{ds}.pt", map_location="cpu")
    Y = pt["matrix"].numpy().astype(np.float32)
    # same permutation as main() line 299-300 (seed 42)
    perm = np.random.default_rng(seed=42).permutation(Y.shape[0])
    WORK.mkdir(exist_ok=True)
    np.savez(WORK / f"{ds}.npz", Y=Y, perm=perm)
    print(f"{ds}: {Y.shape[0]} models x {Y.shape[1]} items, binary={bool(np.isin(Y, [0, 1]).all())}", flush=True)
    sys.exit(0)

assert stage == "run", stage
torch.set_num_threads(int(os.environ.get("THREADS", "5")))
sys.argv = ["gd_cluster_mlp.py", ds, str(N_ANCHORS)]


def load(name):
    spec = importlib.util.spec_from_file_location(name, METHODS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# both modules seed random/numpy/torch with 42 at import; mlp last, so main() starts from the script's own state
lin = load("gd_cluster_linear")
mlp = load("gd_cluster_mlp")

gen_orig, eval_orig = mlp.generate_anchors_mlp_high, mlp.gradient_descent_mlp_evaluation
anchor_log, eval_log, splits = [], [], {}


def gen_rec(*a, **k):
    anchors = gen_orig(*a, **k)
    anchor_log.append([int(i) for i in anchors])
    return anchors


def eval_rec(Y_train, Y_valid, Y_test, *a, **k):
    splits.setdefault("s", (Y_train, Y_valid, Y_test))
    r = eval_orig(Y_train, Y_valid, Y_test, *a, **k)
    eval_log.append(r)
    return r


mlp.generate_anchors_mlp_high, mlp.gradient_descent_mlp_evaluation = gen_rec, eval_rec

cwd = WORK / f"orig_cwd_{ds}"
shutil.rmtree(cwd, ignore_errors=True)
(cwd / "preprocess_data").mkdir(parents=True)
(cwd / "preprocess_data" / f"{ds}.pt").symlink_to(DATA / f"{ds}.pt")
os.chdir(cwd)

t0 = time.perf_counter()
mlp.main()
main_seconds = time.perf_counter() - t0
runs = [{"mae": r["best_test_error"], "tau": float(r["best_test_tau"]), "anchors": a} for a, r in zip(anchor_log, eval_log) if r]
if len(runs) < 10:
    sys.exit(f"orig main() finished {len(runs)}/10 runs, see log")
print(f"orig main {ds}: mae={np.mean([r['mae'] for r in runs]):.5f} tau={np.mean([r['tau'] for r in runs]):.4f} ({main_seconds:.0f}s)", flush=True)

Y_train, Y_valid, Y_test = splits["s"]
# main() puts the splits on cuda:0 when a GPU is visible; gpu_id=None would build the model on cpu
GPU_ID = Y_train.device.index if Y_train.is_cuda else None
prep = np.load(WORK / f"{ds}.npz")
Y_test_prep = prep["Y"][prep["perm"][:200]]


def res(r):
    return None if r is None else {"mae": r["best_test_error"], "tau": float(r["best_test_tau"])}


# linear-GD aggregator (gd_cluster_linear.py) on the same anchor sets as the MLP runs
linear_on_orig = [res(lin.gradient_descent_mlp_evaluation(Y_train, Y_valid, Y_test, r["anchors"], LR, EPOCHS, PATIENCE, GPU_ID)) for r in runs]

ours = json.loads((WORK / f"ours_{ds}.json").read_text())
ours_anchors = ours["protocol"]["42"]["anchors"]
mlp_on_ours = [res(eval_orig(Y_train, Y_valid, Y_test, ours_anchors, LR, EPOCHS, PATIENCE, GPU_ID)) for _ in range(N_REP_OURS)]
linear_on_ours = [res(lin.gradient_descent_mlp_evaluation(Y_train, Y_valid, Y_test, ours_anchors, LR, EPOCHS, PATIENCE, GPU_ID)) for _ in range(N_REP_OURS)]
for name, v in [("linear_on_orig", linear_on_orig), ("mlp_on_ours", mlp_on_ours), ("linear_on_ours", linear_on_ours)]:
    ok = [x for x in v if x]
    print(f"orig {name} {ds}: mae={np.mean([x['mae'] for x in ok]):.5f} tau={np.mean([x['tau'] for x in ok]):.4f}", flush=True)

write_json(WORK / f"orig_{ds}.json", {
    "dataset": ds,
    "n_train": int(Y_train.shape[0]), "n_valid": int(Y_valid.shape[0]), "n_test": int(Y_test.shape[0]),
    # main() uses the first 200 permuted models as test, the next 200 as valid
    "split_matches_prepare": bool(np.array_equal(Y_test.cpu().numpy(), Y_test_prep)),
    "init_strategy": {"mmlu": "random", "winogrande": "random"}.get(ds, "kmeans"),
    "main_runs": runs,
    "main_seconds": main_seconds,
    "linear_on_orig": linear_on_orig,
    "mlp_on_ours": mlp_on_ours,
    "linear_on_ours": linear_on_ours,
    "env": env_snapshot(HERE),
})
