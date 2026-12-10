"""Poster-ready versions of the two caution figures (large text, the sign flip made visible).

Reads only saved results (no models, no simulation, seconds):
  results/shap/caution_transfer.csv        (agents/xai/caution_transfer.py)
  results/caution/caution_intervention.csv (agents/xai/caution_intervention.py)
Writes:
  results/poster/poster_caution_flip.png
  results/poster/poster_caution_intervention.png

Run from the repo root:  python -m agents.xai.poster_figures
"""
import logging
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # quiet if Arial is missing

# Real Arial: put Arial .ttf files in ~/fonts (never in the repository: Arial is a licensed font).
from matplotlib import font_manager
import glob
for _path in glob.glob(os.path.expanduser("~/fonts/*.ttf")) + glob.glob(os.path.expanduser("~/fonts/*.TTF")):
    font_manager.fontManager.addfont(_path)

TRANSFER = "results/shap/caution_transfer.csv"
INTERVENTION = "results/caution/caution_intervention.csv"
OUT = "results/poster"
COLORS = {"A": "#3d8fb5", "informed": "#173f55"}   # poster blue + dark navy (CVD ΔE 26, both ≥ 3:1 on white)
MARKERS = {"A": "o", "informed": "s"}               # shapes too, so the two blues never rely on colour alone
LINES = {"A": "-", "informed": "--"}
LABELS = {"A": "A (day-0 reading)", "informed": "informed (knows soil)"}
TEXT = "#16313f"
MUTED = "#4f6b7a"
BG = "#dcf0fa"         # very light baby blue background
GRID = "#ffffff"       # white grid lines on the blue
T_95_10 = 2.262

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13,
    "ytick.labelsize": 13, "legend.fontsize": 13, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT, "axes.titleweight": "bold",
})


def style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def caution_flip():
    data = pd.read_csv(TRANSFER)
    data["caution"] = 1.0 - data.trigger_raw      # higher = waters earlier = more cautious
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
    panels = [("home", "Where it was trained (FAO-56)"),
              ("nicosia_zeroshot", "New crop model (AquaCrop)")]
    for ax, (col, title) in zip(axes, panels):
        for agent in ["A", "informed"]:
            g = data[data.agent == agent]
            ax.scatter(g.caution, g[col], s=85, color=COLORS[agent], marker=MARKERS[agent], edgecolor="white",
                       linewidth=1.5, label=LABELS[agent], zorder=3)
        r, _ = spearmanr(data.caution, data[col])
        verdict = "more caution: lower reward" if r < 0 else "more caution: higher reward"
        ax.set_title(f"{title}\n", loc="left")
        ax.text(0, 1.02, f"{verdict}  (Spearman {r:+.2f})", transform=ax.transAxes,
                color=MUTED, fontsize=13)
        ax.set_xlabel("caution (how early it waters)")
        style(ax)
    axes[0].set_ylabel("reward per season\n(higher = better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{OUT}/poster_caution_flip.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def ci(values):
    v = np.asarray(values, dtype=float)
    return T_95_10 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0


def caution_intervention():
    df = pd.read_csv(INTERVENTION)
    keys = ["agent", "seed", "world", "site"]
    base = df[df.offset_mm == 0][keys + ["reward"]].rename(columns={"reward": "reward0"})
    df = df.merge(base, on=keys)
    df["change"] = df.reward - df.reward0
    offsets = sorted(df.offset_mm.unique())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    panels = [("FAO-56", ["leuven", "nicosia", "seville"], "Where it was trained: worse"),
              ("AquaCrop", ["nicosia", "seville"], "New crop model: better")]
    for ax, (world, sites, title) in zip(axes, panels):
        for k, agent in enumerate(["A", "informed"]):
            g = (df[(df.world == world) & (df.agent == agent) & df.site.isin(sites)]
                 .groupby(["seed", "offset_mm"]).change.mean().unstack("offset_mm"))
            x = np.array(offsets) + (k - 0.5) * 0.6          # small sideways shift so bars don't overlap
            ax.errorbar(x, g.mean().to_numpy(), yerr=[ci(g[o]) for o in offsets],
                        color=COLORS[agent], marker=MARKERS[agent], markersize=8, linewidth=2.5, capsize=4,
                        linestyle=LINES[agent],
                        elinewidth=1.5, label=LABELS[agent], zorder=3)
        ax.axhline(0, color=MUTED, linewidth=1.2)
        ax.set_title(title, loc="left")
        ax.set_xticks(offsets)
        ax.set_xlabel("made to water earlier by (mm)")
        style(ax)
    axes[0].set_ylabel("reward change\n(higher = better)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.text(0.99, 0.01, "mean ± 95% CI over 10 seeds; same trained agents, nothing retrained",
             ha="right", color=MUTED, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{OUT}/poster_caution_intervention.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    caution_flip()
    caution_intervention()
    print(f"figures in {OUT}/: poster_caution_flip.png, poster_caution_intervention.png")


if __name__ == "__main__":
    main()