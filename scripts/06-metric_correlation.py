# Item-level Pearson correlation between the automated metric and human scores in each metric-noise scenario.

import os

import numpy as np
import toml

from efficient_eval_bench.data import _DATA

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../")

out = {}
for scenario in ["base", "Metric noise 0.5", "Metric noise 1.0", "Metric noise 2.0", "Metric by group"]:
    rs = []
    for seed in range(5):
        data = _DATA[scenario](seed=seed)
        models = list(data[0]["scores"])
        human = np.array([[item["scores"][m] for m in models] for item in data]).ravel()
        metric = np.array([[item["scores_metrics"][m]["metric"] for m in models] for item in data]).ravel()
        rs.append(np.corrcoef(human, metric)[0, 1])
    out[scenario] = {"r": float(np.mean(rs))}
    print(scenario, out[scenario])

with open("computed/06-metric_correlation.toml", "w") as f:
    toml.dump(out, f)
