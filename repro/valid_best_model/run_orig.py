# original PULSE pipeline (orig/test_with_train_side.py stages A-C), driven in-process
# usage: run_orig.py prep | run_orig.py run
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIG = HERE / "orig"
DATA = HERE / "data"
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ORIG))
from common import env_snapshot, write_json

SMOKE = os.environ.get("SMOKE") == "1"
# README "Caveat: env vars matter": the paper's runs assume no in-bandit warmup and a retrain every 1000 steps
os.environ["SI_WARMUP_STEPS"] = "0"
os.environ["SI_TRAIN_EVERY"] = "1000"
os.environ["SI_INIT_PULLS_PER_ARM"] = "1"

import torch

import bandit_si
import test_with_train_side as tws
from build_test_subsets import generate_test_delta_subsets
from data_loaders import load_train_test_stack

# configs/cvopt_<family>.json "selected"; Bench 1 = MMLU-Pro, Bench 2 = BBH composite (paper Sec. 4)
FAMILIES = {"MMLU": {"stage1_lam": 0.001}, "bbh": {"stage1_lam": 0.01}}
DELTAS = ["0.02", "0.03"]
MF = dict(mf_rank=100, mf_init_epochs=5, stage1_lr=0.01, prewarm_epochs=50, prewarm_lr=0.01, prewarm_lam=0.01)
BATCH = 64
BUDGET = 400_000
A = 1.0
N_SEEDS = int(os.environ.get("VBM_SEEDS", "100"))
VARIANTS = ["std_wor", "cv_wor"]
if SMOKE:
    FAMILIES = {"bbh": FAMILIES["bbh"]}
    DELTAS = ["0.02"]
    BUDGET = 70_400
    N_SEEDS = 3
WORKERS = int(os.environ.get("VBM_WORKERS", "8"))
# stages A/B ran on GPU in the paper (batch 131072); stage C (bandit + retrains) on CPU
DEVICE = os.environ.get("VBM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


def settings():
    for fam in FAMILIES:
        for d in DELTAS:
            yield fam, d


def paths(fam, d):
    return str(DATA / fam / "train.csv"), str(DATA / fam / f"test_delta_{d}.csv")


def kw(fam):
    return dict(MF, stage1_lam=FAMILIES[fam]["stage1_lam"])


def chdir(fam):
    # the original writes caches relative to cwd (output_si/...)
    cwd = WORK / "orig_cwd" / fam
    cwd.mkdir(parents=True, exist_ok=True)
    os.chdir(cwd)


def prep():
    torch.set_num_threads(os.cpu_count() or 1)
    if DEVICE == "cpu":
        # the CPU branch of _load_or_fit_train_master uses batch 4096 (40x more Adam steps than the paper's GPU run);
        # route it through the device kernel with the GPU batch instead
        def gpu_like(X, mask, rank, n_epochs, lr, lam, batch_size):
            return bandit_si._train_mf_device_local(X, mask, rank, lr=lr, n_epochs=n_epochs, lam=lam,
                                                    batch_size=131072, device="cpu", log_prefix="train-master")
        tws.train_nuclear_mf = gpu_like
    meta = {}
    for fam in FAMILIES:
        test_csv = DATA / fam / "test.csv"
        if not all((DATA / fam / f"test_delta_{d}.csv").exists() for d in DELTAS):
            generate_test_delta_subsets(targets=tuple(float(d) for d in DELTAS), src=str(test_csv))
    for fam, d in settings():
        chdir(fam)
        train_path, test_path = paths(fam, d)
        t0 = time.perf_counter()
        tws.populate_prewarm_cache(n_seeds=N_SEEDS, seed_start=0, batch_size=BATCH, device=DEVICE,
                                   test_path=test_path, train_path=train_path, **kw(fam))
        M_full, test_pos = load_train_test_stack(test_path=test_path, train_path=train_path)
        X = M_full.numpy()
        np.save(WORK / f"full_{fam}_{d}.npy", X)
        np.save(WORK / f"testpos_{fam}_{d}.npy", test_pos.numpy())
        means = X[test_pos.numpy()].mean(axis=1)
        top = np.sort(means)[::-1]
        meta[f"{fam}_{d}"] = {"n_train": int(X.shape[0] - len(test_pos)), "n_test": int(len(test_pos)), "n_items": int(X.shape[1]),
                              "top_mean": float(top[0]), "gap_top2": float(top[0] - top[1]), "prep_seconds": time.perf_counter() - t0}
        print(f"orig prep {fam} {d}: {meta[f'{fam}_{d}']}", flush=True)
    write_json(WORK / "orig_prep.json", {"device": DEVICE, "settings": meta})


G = {}


def init_worker(fam, d):
    X = np.load(WORK / f"full_{fam}_{d}.npy")
    pos = np.load(WORK / f"testpos_{fam}_{d}.npy")
    G["M"] = torch.from_numpy(X)
    G["pos"] = torch.from_numpy(pos)
    means = X[pos].mean(axis=1)
    G["best"] = int(np.argmax(means))
    G["topk"] = np.argsort(means)[-5:]
    G["eps"] = np.where(means >= means[G["best"]] - 0.05)[0]
    chdir(fam)
    tws._set_si_env("cpu", MF["mf_rank"], MF["mf_init_epochs"], paths(fam, d)[1], stage1_lr=MF["stage1_lr"],
                    stage1_lam=FAMILIES[fam]["stage1_lam"], prewarm_epochs=MF["prewarm_epochs"],
                    prewarm_lr=MF["prewarm_lr"], prewarm_lam=MF["prewarm_lam"])


def work(task):
    variant, idx = task
    t0 = time.perf_counter()
    res = bandit_si.run_single_variant_wor_si(
        (variant, idx, G["M"], G["pos"], G["best"], G["topk"], G["eps"], BUDGET, BATCH, A, 1.0, 0.0))
    return variant, idx, res["hist_top1"].astype(np.int8), res["predicted_arm"], time.perf_counter() - t0


def run():
    out = {}
    ctx = multiprocessing.get_context("spawn")
    for fam, d in settings():
        tasks = [(v, i) for i in range(N_SEEDS) for v in VARIANTS]
        rows = {v: {} for v in VARIANTS}
        t0 = time.perf_counter()
        with ctx.Pool(WORKERS, initializer=init_worker, initargs=(fam, d)) as pool:
            for variant, idx, hist, pred, sec in pool.imap_unordered(work, tasks):
                rows[variant][idx] = (hist, pred, sec)
                print(f"orig {fam} {d} {variant} seed_idx={idx} final_top1={hist[-1]} pred={pred} ({sec:.0f}s)", flush=True)
        for v in VARIANTS:
            hists = [rows[v][i][0] for i in range(N_SEEDS)]
            L = min(len(h) for h in hists)
            np.save(WORK / f"orig_top1_{fam}_{d}_{v}.npy", np.stack([h[:L] for h in hists]))
        out[f"{fam}_{d}"] = {
            "seconds": time.perf_counter() - t0,
            "seconds_per_seed": {v: float(np.mean([rows[v][i][2] for i in range(N_SEEDS)])) for v in VARIANTS},
            "predicted_arm": {v: [int(rows[v][i][1]) for i in range(N_SEEDS)] for v in VARIANTS},
        }
    write_json(WORK / "orig.json", {"batch": BATCH, "budget": BUDGET, "n_seeds": N_SEEDS, "smoke": SMOKE,
                                    "settings": out, "env": env_snapshot(HERE)})


if __name__ == "__main__":
    {"prep": prep, "run": run}[sys.argv[1]]()
