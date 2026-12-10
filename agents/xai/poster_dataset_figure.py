"""Poster figure for the Dataset section: rain vs. crop water demand (ET0) per maize season.

For each city: the 125-day maize season from its planting date, every year 1990-2023;
total rain and total reference evapotranspiration (ET0) per season, averaged over the years.
Reads data/weather_<site>.csv (columns date, rain, et0). Same style as poster_figures.py.

Run from the repo root:  python -m agents.xai.poster_dataset_figure
Writes: results/poster/poster_dataset_climate.png
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agents.xai.poster_figures import TEXT, style   # also sets fonts, colours and background

PLANTING = {"leuven": "05-01", "nicosia": "04-01", "seville": "04-15"}   # same as the experiments

SEASON_DAYS = 125
YEARS = range(1990, 2024)
OUT = "results/poster"
COLORS = {"rain": "#3d8fb5", "et0": "#173f55"}


def season_totals(site, start_mmdd):
    df = pd.read_csv(f"data/weather_{site}.csv", parse_dates=["date"]).set_index("date")
    rain, et0 = [], []
    for year in YEARS:
        start = pd.Timestamp(f"{year}-{start_mmdd}")
        season = df.loc[start: start + pd.Timedelta(days=SEASON_DAYS - 1)]
        if len(season) < SEASON_DAYS:
            continue
        rain.append(season["rain"].sum())
        et0.append(season["et0"].sum())
    return float(np.mean(rain)), float(np.mean(et0)), len(rain)


def main():
    os.makedirs(OUT, exist_ok=True)
    sites = list(PLANTING)
    totals = {site: season_totals(site, PLANTING[site]) for site in sites}
    for site, (rain, et0, n) in totals.items():
        print(f"{site:8s}: rain {rain:4.0f} mm, ET0 {et0:4.0f} mm per season ({n} seasons)")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(sites))
    width = 0.36
    for k, (key, label) in enumerate([("rain", "rain"), ("et0", "water demand (ET₀)")]):
        values = [totals[s][0] if key == "rain" else totals[s][1] for s in sites]
        bars = ax.bar(x + (k - 0.5) * (width + 0.03), values, width, color=COLORS[key], label=label, zorder=3)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 8, f"{v:.0f}", ha="center", va="bottom",
                    color=TEXT, fontsize=12)
    ax.set_xticks(x, [s.capitalize() for s in sites])
    ax.set_ylabel("mm per maize season")
    ax.set_title("Rain vs. water demand per season", loc="left")
    style(ax)
    ax.tick_params(axis="x", length=0, labelsize=15, colors=TEXT)
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(0, max(t[1] for t in totals.values()) * 1.15)
    fig.tight_layout()
    fig.savefig(f"{OUT}/poster_dataset_climate.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"figure: {OUT}/poster_dataset_climate.png")


if __name__ == "__main__":
    main()