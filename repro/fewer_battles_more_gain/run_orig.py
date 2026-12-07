# runs orig/main.py:adaptive_arena unchanged; Dataset.get_sample and get_index are wrapped only to log battles and selections
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIG = HERE / "orig"
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import env_snapshot, write_json

SMOKE = os.environ.get("SMOKE") == "1"
SEEDS = [2023] if SMOKE else [2023, 2024, 2025, 2026, 2027]
DATASETS = ["Chatbot", "PPE"]
SELECTORS = ["A-optim", "Random"]
C = np.log(10) / 400
N_ITEMS = 2000


def item_path(ds, seed):
    return WORK / f"items_{ds}_{seed}.npy"


def init_worker():
    global main, LOG, STEPS
    os.chdir(ORIG)
    sys.path.insert(0, str(ORIG))
    # setting.py calls parse_args() at import
    sys.argv = ["main.py"]
    import warnings

    import torch

    warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
    torch.set_num_threads(1)
    import dataset
    import main as m

    main = m
    LOG, STEPS = [], []
    base = dataset.Dataset
    orig_get_sample = base.get_sample

    def logged_sample(self, i, j):
        label = orig_get_sample(self, i, j)
        LOG.append((int(i), int(j), float(label)))
        return label

    base.get_sample = logged_sample

    class ItemDataset(base):
        # battle on the next unused item: i wins iff its item-level score is higher (continuous, no ties)
        S = None

        def get_sample(self, i, j):
            item = len(LOG)
            label = 1.0 if self.S[item, i] > self.S[item, j] else 0.0
            LOG.append((int(i), int(j), label))
            return label

    main.ItemDataset, main.BaseDataset = ItemDataset, base
    orig_get_index = main.get_index

    def logged_index(R_0, data, data_num, method, model_index):
        i, j = orig_get_index(R_0, data, data_num, method, model_index)
        if method == "A-optim":
            STEPS.append({"n_battles": len(data["model_a"]), "R": [float(x) for x in R_0], "pair": [int(i), int(j)]})
        return i, j

    main.get_index = logged_index


def run(job):
    LOG.clear()
    STEPS.clear()
    printed = []
    main.print = lambda *a: printed.append(a)
    p = main.params
    p.device, p.model_num, p.seed = "cpu", 20, [job["seed"]]
    p.data_path = f"data/{job['ds']}.csv"
    p.is_simu, p.method, p.select_method = job["simu"], job["method"], job["select"]
    if job["part"] == "items":
        main.ItemDataset.S = np.load(item_path(job["ds"], job["seed"]))
        main.Dataset = main.ItemDataset
    else:
        main.Dataset = main.BaseDataset
    t0 = time.perf_counter()
    main.adaptive_arena()
    aucs = [a[2] for a in printed if len(a) == 3 and isinstance(a[2], list)][-1]
    out = {**job, "aucs": [float(x) for x in aucs], "seconds": time.perf_counter() - t0}
    (WORK / "orig_runs").mkdir(exist_ok=True)
    (WORK / "orig_runs" / f"{job['key']}.json").write_text(json.dumps({**out, "battles": LOG, "steps": STEPS}))
    print(f"orig {job['key']}: aucs={np.round(aucs, 4).tolist()} ({out['seconds']:.0f}s)", flush=True)
    return out


def jobs():
    js = []
    if SMOKE:
        env = [("Chatbot", True, "m-ELO", s) for s in SELECTORS] + [("Chatbot", False, "ELO", "A-optim")]
    else:
        env = [(d, simu, m, s) for d in DATASETS for simu in (False, True) for m in ("ELO", "m-ELO") for s in SELECTORS]
    for ds, simu, method, sel in env:
        for seed in SEEDS:
            js.append({"part": "env", "ds": ds, "simu": simu, "method": method, "select": sel, "seed": seed})
    for ds in DATASETS[:1] if SMOKE else DATASETS:
        for sel in SELECTORS:
            for seed in SEEDS:
                js.append({"part": "items", "ds": ds, "simu": True, "method": "m-ELO", "select": sel, "seed": seed})
    for j in js:
        j["key"] = f"{j['part']}_{j['ds']}_{'simu' if j['simu'] else 'real'}_{j['method']}_{j['select']}_{j['seed']}"
    return js


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    for ds in DATASETS:
        R_star = np.load(ORIG / "data" / f"{ds}.npy")
        for seed in SEEDS:
            # item-level scores whose pairwise comparisons follow Bradley-Terry with the original's ground truth
            rng = np.random.default_rng(10_000 + seed)
            np.save(item_path(ds, seed), C * R_star[None, :] + rng.gumbel(size=(N_ITEMS, len(R_star))))
    js = jobs()
    workers = int(os.environ.get("AA_WORKERS", "8"))
    with mp.get_context("spawn").Pool(min(workers, len(js)), initializer=init_worker) as pool:
        runs = pool.map(run, js, chunksize=1)
    write_json(WORK / "orig.json", {"runs": runs, "seeds": SEEDS, "n_items": N_ITEMS, "smoke": SMOKE, "env": env_snapshot(HERE)})
