from pathlib import Path

import numpy as np
import toml
from scipy.stats import spearmanr

COMPUTED = Path(__file__).resolve().parents[1] / "computed"
# Negate MAE so that higher scores are better for every metric.
METRIC_DIRECTIONS = {"corr_tau": 1, "corr_wtau": 1, "mae_model": -1, "mae_item": -1}


def main() -> None:
    results = toml.load(COMPUTED / "01-results_all.toml")
    scores = [
        [direction * np.nanmean([run.get(metric, np.nan) for run in runs.values()]) for metric, direction in METRIC_DIRECTIONS.items()]
        for method, runs in results.items()
        if method != "Random (uniform)"
    ]
    matrix = spearmanr(scores, nan_policy="omit").statistic
    spearman = {metric: dict(zip(METRIC_DIRECTIONS, row)) for metric, row in zip(METRIC_DIRECTIONS, matrix.tolist())}

    with (COMPUTED / "04-results_meta_meta.toml").open("w") as output:
        toml.dump({"spearman": spearman}, output)


if __name__ == "__main__":
    main()
