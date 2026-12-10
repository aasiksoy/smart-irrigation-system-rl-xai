"""Poster figure: how the sensor setup changes A's reward (no retraining), hot cities.

Bars = A's reward change vs. the root-zone-average sensor it was trained with, mean over
Nicosia + Seville, with 95% CI over 10 seeds. Reads results/point_sensor/multi_sensor.csv
(agents/point_sensor/eval_multi_sensor.py). Same style as poster_figures.py.

Run from the repo root:  python -m agents.xai.poster_sensor_figure
Writes: results/poster/poster_sensor_depth.png
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agents.xai.poster_figures import MUTED, TEXT, ci, style   # also sets fonts, colours and background

CSV = "results/point_sensor/multi_sensor.csv"
OUT = "results/poster"
REFERENCE = "root-zone average (as trained)"
SETUPS = {
    "point sensor 20-30 cm": "1 sensor\n(20–30 cm)",
    "2 sensors (15, 45 cm)": "2 sensors\n(15 + 45 cm)",
    "3 sensors (15, 35, 55 cm)": "3 sensors\n(15 + 35 + 55 cm)",
}
HIGHLIGHT = "2 sensors (15, 45 cm)"
SITES = ["nicosia", "seville"]


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(CSV)
    df = df[(df.agent == "A") & df.site.isin(SITES)]
    per_seed = df.groupby(["sensor", "seed"]).reward.mean().unstack("sensor")
    change = {s: per_seed[s] - per_seed[REFERENCE] for s in SETUPS}

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(SETUPS))[::-1]
    for yi, setup in zip(y, SETUPS):
        values = change[setup]
        mean, half = values.mean(), ci(values)
        color = "#3d8fb5" if setup == HIGHLIGHT else "#173f55"
        ax.errorbar(mean, yi, xerr=half, fmt="o", markersize=13, color=color, ecolor=color,
                    elinewidth=2.5, capsize=6, zorder=3)
        print(f"{setup:28s}: {mean:+.2f} ± {half:.2f} (worse in {int((values < 0).sum())}/{len(values)} seeds)")
        label = "≈ 0 (no loss)" if abs(mean) < 0.5 else f"{mean:+.1f}"
        ax.text(mean - half - 0.35, yi, label, va="center", ha="right", color=TEXT, fontsize=13,
                fontweight="bold" if setup == HIGHLIGHT else "normal")
    ax.axvline(0, color=MUTED, linewidth=1.2)
    ax.set_yticks(y, list(SETUPS.values()))
    ax.tick_params(axis="y", length=0, labelsize=13, colors=TEXT)
    ax.set_xlabel("reward change vs. the sensor it was trained with\n(hot cities, higher = better)")
    ax.set_title("Two well-placed sensors need no retraining", loc="left")
    left = min(v.mean() - ci(v) for v in change.values())
    ax.set_xlim(left - 2.8, 2.0)
    ax.set_ylim(-0.6, len(SETUPS) - 0.4)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#ffffff", linewidth=1)
    fig.tight_layout()
    fig.savefig(f"{OUT}/poster_sensor_depth.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"figure: {OUT}/poster_sensor_depth.png")


if __name__ == "__main__":
    main()