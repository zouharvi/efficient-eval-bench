import os

import numpy as np

SMOKE = os.environ.get("SMOKE", "0") == "1"

# Table 10 of arXiv:2203.06063 (annotation complexity, 200 runs, delta_acc=0.05); None = "> 10^6"
PAPER = {
    "uniform": {"wmt16-tur-eng": 19479, "wmt16-ron-eng": 24647, "wmt16-cze-eng": 10262, "wmt16-deu-eng": 3032, "wmt15-fin-eng": 2837, "wmt15-rus-eng": 12265, "wmt15-deu-eng": 17795},
    "BTM": {"wmt16-tur-eng": 32010, "wmt16-ron-eng": 17456, "wmt16-cze-eng": None, "wmt16-deu-eng": 2249, "wmt15-fin-eng": 2926, "wmt15-rus-eng": 11108, "wmt15-deu-eng": 8328},
    "RUCB": {"wmt16-tur-eng": 3125, "wmt16-ron-eng": 5697, "wmt16-cze-eng": 3329, "wmt16-deu-eng": 1636, "wmt15-fin-eng": 1655, "wmt15-rus-eng": 4536, "wmt15-deu-eng": 6222},
    "RCS": {"wmt16-tur-eng": 2442, "wmt16-ron-eng": 3924, "wmt16-cze-eng": 3370, "wmt16-deu-eng": 1537, "wmt15-fin-eng": 2662, "wmt15-rus-eng": 3867, "wmt15-deu-eng": 5296},
    "RMED": {"wmt16-tur-eng": 2028, "wmt16-ron-eng": 5113, "wmt16-cze-eng": 1612, "wmt16-deu-eng": 864, "wmt15-fin-eng": 1707, "wmt15-rus-eng": 1929, "wmt15-deu-eng": 4047},
}

# configs/algorithm/default_all_no_if_pl.json
ALGOS = {
    "uniform": {"algorithm": "UniformExploration", "pure_exploration": False},
    "BTM": {"algorithm": "BeatTheMeanBandit", "gamma": 1.3, "pure_exploration": False},
    "RUCB": {"algorithm": "RelativeUCB", "exploratory_constant": 0.51, "pure_exploration": False},
    "RCS": {"algorithm": "RelativeConfidenceSampling", "exploratory_constant": 0.501, "pure_exploration": False},
    "RMED": {"algorithm": "RMED1", "kweight": 0.3, "pure_exploration": False},
}
ENV_ALGOS = ["uniform", "BTM", "RMED"]

# csv, time_horizon (configs/feedback/wmt_all.json num_steps; cze-eng's 2000 is below its Table 10 values, so 40000),
# simulated steps (>= ~2x the largest finite Table 10 value)
DATASETS = {
    "wmt16-tur-eng": ("wmt16-master/data/wmt16.tur-eng.csv", 100000, 100000),
    "wmt16-ron-eng": ("wmt16-master/data/wmt16.ron-eng.csv", 50000, 50000),
    "wmt16-cze-eng": ("wmt16-master/data/wmt16.cze-eng.csv", 40000, 40000),
    "wmt16-deu-eng": ("wmt16-master/data/wmt16.deu-eng.csv", 50000, 20000),
    "wmt15-fin-eng": ("wmt15-master/data/wmt15.fin-eng.csv", 500000, 20000),
    "wmt15-rus-eng": ("wmt15-master/data/wmt15.rus-eng.csv", 500000, 40000),
    "wmt15-deu-eng": ("wmt15-master/data/wmt15.deu-eng.csv", 500000, 50000),
}

RUNS = int(os.environ.get("AE_RUNS", "20" if SMOKE else "200"))
BASE_SEED = 42
DELTA_ACC = 0.05
ENV_ITEMS = 20000
WORKERS = int(os.environ.get("AE_WORKERS", str(os.cpu_count() or 1)))


def selected_datasets():
    names = os.environ.get("AE_DATASETS", "wmt16-tur-eng" if SMOKE else ",".join(DATASETS)).split(",")
    return {n: DATASETS[n] for n in names}


def sim_steps(name):
    return 20000 if SMOKE else DATASETS[name][2]


def grid(n_arms, steps):
    return np.unique(np.round(np.geomspace(n_arms, steps, 120)).astype(int))


def complexity(acc, xs, delta=DELTA_ACC):
    # min x' such that mean accuracy > 1 - delta for every x >= x' (experiments.py:min_sample_complexity)
    ok = np.cumprod((acc > 1 - delta)[::-1])[::-1].astype(bool)
    idx = np.where(ok)[0]
    return int(xs[idx[0]]) if len(idx) else None


class LabelList:
    # samples[(i, j)] of the dense environment: item t gives label 1 / 0 / 0.5 from comparing y_i[t] and y_j[t]
    def __init__(self, yi, yj):
        self.yi, self.yj = yi, yj

    def __len__(self):
        return len(self.yi)

    def __getitem__(self, t):
        a, b = self.yi[t], self.yj[t]
        return {"label": 1.0 if a > b else (0.0 if a < b else 0.5)}
