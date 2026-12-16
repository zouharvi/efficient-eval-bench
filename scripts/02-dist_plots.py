import math
import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats
import toml

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../")

plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "stix"

RANDOM_METHOD = "Random (uniform)"
METRIC = "mae_item"

CATEGORIES: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "models": (
        "Number of models",
        [
            ("4", "4 models"),
            ("16", "base"),
            ("64", "64 models"),
            ("256", "256 models"),
        ],
    ),
    "multitask": (
        "Number of tasks",
        [
            ("1", "base"),
            ("2", "Multitask 2"),
            ("4", "Multitask 4"),
            ("8", "Multitask 8"),
            ("16", "Multitask 16"),
        ],
    ),
    "model_hetero": (
        "Model heteroscedasticity",
        [
            ("none", "base"),
            ("1", "Model heteroscedasticity 1"),
            ("2", "Model heteroscedasticity 2"),
            ("3", "Model heteroscedasticity 3"),
        ],
    ),
    "item_hetero": (
        "Item heteroscedasticity",
        [
            ("none", "base"),
            ("1", "Item heteroscedasticity 1"),
            ("2", "Item heteroscedasticity 2"),
            ("3", "Item heteroscedasticity 3"),
        ],
    ),
    "metric_noise": (
        "Metric noise",
        [
            ("none", "base"),
            ("0.5", "Metric noise 0.5"),
            ("1.0", "Metric noise 1.0"),
            ("2.0", "Metric noise 2.0"),
        ],
    ),
    "annot_strict": (
        "Annotator strictness",
        [
            ("none", "base"),
            ("1", "Annotator strict 1"),
            ("2", "Annotator strict 2"),
            ("3", "Annotator strict 3"),
        ],
    ),
    "annot_inconsistency": (
        "Annotator inconsistency",
        [
            ("none", "base"),
            ("1", "Annotator inconsistency 1"),
            ("2", "Annotator inconsistency 2"),
            ("3", "Annotator inconsistency 3"),
        ],
    ),
    "annot_replacement": (
        "Annotator replacement",
        [
            ("none", "base"),
            ("1", "Annotator replacement 1"),
            ("2", "Annotator replacement 2"),
            ("3", "Annotator replacement 3"),
        ],
    ),
}


def main() -> None:
    with open("computed/01-results_all.toml", "r") as f:
        results = toml.load(f)

    for cat_key, (xlabel, items) in CATEGORIES.items():
        cur_metric = "mae_model" if cat_key == "multitask" else METRIC
        cur_ylabel = r"Model MAE" if cat_key == "multitask" else r"Item MAE"
        y_cap = 0.16 if cat_key == "multitask" else None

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
                scores_plot = np.minimum(scores, y_cap) if y_cap is not None else scores
                kde = scipy.stats.gaussian_kde(scores_plot, bw_method=0.15)
                y_hi = min(float(scores.max()), y_cap) if y_cap is not None else float(scores.max())
                y = np.sort(np.unique(np.append(np.linspace(float(scores.min()), y_hi, 300), rand)))
                y = y[(y >= float(scores.min())) & (y <= y_hi)]
                w = kde(y)
                w_max = float(np.max(w))
                w_scale = 0.42 if len(items) >= 5 else 0.50
                w = w_scale * w / w_max if w_max > 0 else np.zeros_like(w)

                ax.fill_betweenx(y, pos - w - 0.01, pos, where=y <= rand, interpolate=True, color="#16a34a", lw=0, zorder=2) # type: ignore
                ax.fill_betweenx(y, pos - w - 0.01, pos, where=y >= rand, interpolate=True, color="#ef4444", lw=0, zorder=2) # type: ignore

                pct = 100.0 * float(np.mean(scores > rand))
                y_text = rand
                va = "top"
                ax.text(
                    pos + 0.04,
                    min(y_text, 0.24) if cat_key == "annot_strict" or cat_key == "annot_inconsistency" else y_text,
                    f"{pct:.0f}%\nworse\nthan\nrandom", ha="left", va=va, color="black", fontsize=6.5 if len(items) >= 5 else 7, zorder=5)

            ax.hlines(rand, pos - (0.42 if len(items) >= 5 else 0.5), pos + 0.04, color="black", lw=1.4, zorder=4)

        ax.set_xticks(xs)
        ax.set_xticklabels([label for label, _ in items])
        ax.set_xlim(-0.5, len(items) - 0.3)
        if y_cap is not None:
            ax.set_ylim(-0.004, y_cap)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_ylabel(cur_ylabel)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout(pad=0.15)
        plt.savefig(f"computed/02-dist_{cat_key}.svg")
        


if __name__ == "__main__":
    main()
