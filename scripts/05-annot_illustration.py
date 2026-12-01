import os

import matplotlib.pyplot as plt
import numpy as np

from efficient_eval_bench.data import _DATA

plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "stix"

os.chdir(os.path.dirname(__file__) + "/../")
os.makedirs("computed", exist_ok=True)

PANELS = {
    "Stricter": "Annotator strict 3",
    "Less consistent": "Annotator inconsistency 3",
    "Replaced": "Annotator replacement 1",
}
WINDOW = 25

fig, axs = plt.subplots(1, len(PANELS), figsize=(7, 1.9), sharey=False)
for ax, (title, scenario) in zip(axs, PANELS.items()):
    data = _DATA[scenario](seed=0)
    # items x models, observed minus true score
    resid = np.array([[item["scores"][m] - item["scores_true"][m] for m in item["scores"]] for item in data])
    t = np.linspace(0, 1, len(data))
    item_mean = resid.mean(axis=1)

    roll_mean = np.array([resid[max(0, i - WINDOW) : i + WINDOW + 1].mean() for i in range(len(data))])
    roll_sd = np.array([resid[max(0, i - WINDOW) : i + WINDOW + 1].std() for i in range(len(data))])

    ax.axhline(0, color="#991b1b", lw=0.8, ls="--", zorder=2)
    if title != "Replaced":
        ax.fill_between(t, roll_mean - roll_sd, roll_mean + roll_sd, color="#d4d4d4", lw=0, zorder=1)
        ax.scatter(t, item_mean, s=2, color="#737373", lw=0, zorder=2)
        ax.plot(t, roll_mean, color="black", lw=1.4, zorder=3)
    else:
        ax.scatter(t, item_mean, s=2, color="#a3a3a3", lw=0, zorder=2)
        # one segment per annotator: from joining to leaving the pool, at their average residual
        annot = np.array([item["annotator"] for item in data])
        for a in np.unique(annot):
            t_a = t[annot == a]
            ax.plot([t_a.min(), t_a.max()], [item_mean[annot == a].mean()] * 2, color="black", lw=1.4, solid_capstyle="round", zorder=4)

    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Annotation time", fontsize=8)
    ax.set_xticks([0, 1], ["first item", "last item"], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axs[0].set_ylabel("Observed $-$ true score", fontsize=8)
plt.tight_layout(pad=0.2)
plt.savefig("computed/05-annot_illustration.svg")
plt.savefig("computed/05-annot_illustration.pdf")
plt.savefig("computed/05-annot_illustration.png", dpi=200)
