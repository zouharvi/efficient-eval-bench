import math
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import scipy.stats
import toml

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../")

plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "stix"

RANDOM_METHOD = "Random (uniform)"

# (xlabel, metric, ylabel, (y_lo, y_hi), items)
CATEGORIES: dict[str, tuple[str, str, str, tuple[float, float], list[tuple[str, str]]]] = {
    "models": (
        "Number of models",
        "mae_model",
        "Model MAE",
        (-0.004, 0.16),
        [
            ("4", "4 models"),
            ("16", "base"),
            ("64", "64 models"),
            ("256", "256 models"),
        ],
    ),
    "multitask": (
        "Number of tasks",
        "mae_model",
        "Model MAE",
        (-0.004, 0.16),
        [
            ("1", "base"),
            ("2", "Multitask 2"),
            ("4", "Multitask 4"),
            ("8", "Multitask 8"),
            ("16", "Multitask 16"),
        ],
    ),
    "item_hetero": (
        "Item heteroscedasticity",
        "mae_model",
        "Model MAE",
        (-0.008, 0.32),
        [
            ("Base", "base"),
            ("1", "Item heteroscedasticity 1"),
            ("2", "Item heteroscedasticity 2"),
            ("3", "Item heteroscedasticity 3"),
        ],
    ),
    "model_hetero": (
        "Model heteroscedasticity",
        "corr_wtau",
        r"Weighted $\tau$",
        (0.45, 1.02),
        [
            ("Base", "base"),
            ("1", "Model heteroscedasticity 1"),
            ("2", "Model heteroscedasticity 2"),
            ("3", "Model heteroscedasticity 3"),
        ],
    ),
    "metric_noise": (
        "Metric noise",
        "corr_wtau",
        r"Weighted $\tau$",
        (0.55, 1.02),
        [
            ("Base", "base"),
            ("0.5", "Metric noise 0.5"),
            ("1.0", "Metric noise 1.0"),
            ("2.0", "Metric noise 2.0"),
        ],
    ),
    "annot_strict": (
        "Annotator strictness",
        "mae_model",
        "Model MAE",
        (-0.01, 0.40),
        [
            ("Base", "base"),
            ("1", "Annotator strict 1"),
            ("2", "Annotator strict 2"),
            ("3", "Annotator strict 3"),
        ],
    ),
    "annot_inconsistency": (
        "Annotator inconsistency",
        "mae_model",
        "Model MAE",
        (-0.004, 0.16),
        [
            ("Base", "base"),
            ("1", "Annotator inconsistency 1"),
            ("2", "Annotator inconsistency 2"),
            ("3", "Annotator inconsistency 3"),
        ],
    ),
    "annot_replacement": (
        "Annotator replacement",
        "mae_model",
        "Model MAE",
        (-0.004, 0.16),
        [
            ("Base", "base"),
            ("1", "Annotator replacement 1"),
            ("2", "Annotator replacement 2"),
            ("3", "Annotator replacement 3"),
        ],
    ),
}


def main() -> None:
    with open("computed/01-results_all.toml", "r") as f:
        results = toml.load(f)

    for cat_key, (xlabel, cur_metric, cur_ylabel, (y_lo, y_hi), items) in CATEGORIES.items():
        lower_is_better = cur_metric.startswith("mae_")

        plt.figure(figsize=(4.5, 2))
        ax = plt.gca()
        xs = list(range(len(items)))

        for pos, (_, data_name) in enumerate(items):
            rand = float(results[RANDOM_METHOD][data_name][cur_metric])

            scores = np.array(
                [
                    float(vals[data_name][cur_metric])
                    for method_name, vals in results.items()
                    if method_name != RANDOM_METHOD and data_name in vals and not math.isnan(float(vals[data_name][cur_metric]))
                ]
            )
            if len(scores) == 0:
                continue

            if len(scores) > 1 and np.std(scores) > 0:
                c_lo = max(0.0, y_lo) if lower_is_better else y_lo
                c_hi = y_hi if lower_is_better else min(1.0, y_hi)
                clipped_std = float(np.std(np.clip(scores, c_lo, c_hi)))
                full_std = float(np.std(scores))
                bw = 0.15 * (clipped_std / full_std) if clipped_std > 0 else 0.15
                kde = scipy.stats.gaussian_kde(scores, bw_method=bw)
                s_min = max(float(scores.min()), c_lo)
                s_max = min(float(scores.max()), c_hi)
                y = np.sort(np.unique(np.append(np.linspace(s_min, s_max, 300), rand)))
                y = y[(y >= s_min) & (y <= s_max)]
                w = kde(y)
                w_max = float(np.max(w))
                w_scale = 0.42 if len(items) >= 5 else 0.50
                w = w_scale * w / w_max if w_max > 0 else np.zeros_like(w)

                green_where = (y <= rand) if lower_is_better else (y >= rand)
                red_where = (y >= rand) if lower_is_better else (y <= rand)
                ax.fill_betweenx(y, pos - w - 0.01, pos, where=green_where, interpolate=True, color="#16a34a", lw=0, zorder=2)  # type: ignore
                ax.fill_betweenx(y, pos - w - 0.01, pos, where=red_where, interpolate=True, color="#ef4444", lw=0, zorder=2)  # type: ignore

                pct = 100.0 * float(np.mean(scores > rand if lower_is_better else scores < rand))
                if lower_is_better:
                    # Keep 4-line label inside bottom margin when rand is near y_hi (e.g. annot_strict=3)
                    y_text = min(rand, y_lo + 0.55 * (y_hi - y_lo))
                else:
                    y_text = max(rand, y_lo + 0.45 * (y_hi - y_lo))
                ax.text(
                    pos + 0.04,
                    y_text,
                    f"{pct:.0f}%\nworse\nthan\nrandom",
                    ha="left",
                    va="top",
                    color="black",
                    fontsize=6.5 if len(items) >= 5 else 7,
                    zorder=5,
                )

            ax.hlines(rand, pos - (0.42 if len(items) >= 5 else 0.5), pos + 0.04, color="black", lw=1.4, zorder=4)

        ax.set_xticks(xs)
        ax.set_xticklabels([label for label, _ in items])
        ax.set_xlim(-0.5, len(items) - 0.3)
        ax.set_ylim(y_lo, y_hi)
        if lower_is_better:
            ax.invert_yaxis()
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(cur_ylabel)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout(pad=0.15)
        plt.savefig(f"computed/02-dist_{cat_key}.svg")
        


if __name__ == "__main__":
    main()
