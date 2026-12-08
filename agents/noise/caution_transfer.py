"""NOISY-SENSOR COPY of agents/xai/caution_transfer.py (uses agents/noise/transfer_aquacrop.py, default
SENSOR_NOISE = 0.002; results in results/noise0002/). The original script is not touched.

Does caution learned in FAO-56 predict how well an agent transfers to AquaCrop?

Caution of a trained agent (one number per seed): its median learned trigger as a fraction of
the soil's true RAW (from results/shap/soil_trigger.csv, made by agents/xai/soil_trigger.py).
Low = waters early = cautious.

Transfer: per-seed AquaCrop rewards, zero-shot and fine-tuned, parsed from
results/aquacrop_finetune_eval.txt (made by agents/transfer_aquacrop.py eval).
Home: per-seed FAO-56 reward on real weather from results/shap/soil_gap.csv.

Run from the repo root (seconds):  python -m agents.noise.caution_transfer
"""
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agents.noise.transfer_aquacrop import RESULTS

TRIGGERS = f"{RESULTS}/shap/soil_trigger.csv"
GAP = f"{RESULTS}/shap/soil_gap.csv"
TRANSFER = f"{RESULTS}/aquacrop_finetune_eval.txt"
OUT = f"{RESULTS}/shap"
COLORS = {"A": "#257de0", "informed": "#f47230"}   # validated categorical slots 1-2
LINE = re.compile(r"(zeroshot|finetune), (A \+ B|A|informed|blind), seed (\d+) \| leuven\s+(-?[\d.]+) "
                  r"\| nicosia\s+(-?[\d.]+) \| seville\s+(-?[\d.]+)")


def main():
    trig = pd.read_csv(TRIGGERS).dropna()
    trig["ratio"] = trig.trigger / trig.raw
    caution = (trig.groupby(["agent", "seed"])
               .agg(trigger_mm=("trigger", "median"), trigger_raw=("ratio", "median"))
               .reset_index())

    rows = []
    with open(TRANSFER) as f:
        for line in f:
            m = LINE.search(line)
            if m:
                mode, agent, seed, leu, nic, sev = m.groups()
                rows.append({"mode": mode, "agent": agent, "seed": int(seed),
                             "leuven": float(leu), "nicosia": float(nic), "seville": float(sev)})
    transfer = pd.DataFrame(rows)

    gap = pd.read_csv(GAP).groupby("seed")[["reward_A", "reward_informed"]].mean().reset_index()
    home = pd.concat([pd.DataFrame({"agent": "A", "seed": gap.seed, "home": gap.reward_A}),
                      pd.DataFrame({"agent": "informed", "seed": gap.seed, "home": gap.reward_informed})],
                     ignore_index=True)

    data = caution.merge(home, on=["agent", "seed"])
    for mode in ["zeroshot", "finetune"]:
        t = transfer[transfer["mode"] == mode].drop(columns="mode")
        t = t.rename(columns={c: f"{c}_{mode}" for c in ["leuven", "nicosia", "seville"]})
        data = data.merge(t, on=["agent", "seed"], how="left")
    data.to_csv(f"{OUT}/caution_transfer.csv", index=False)

    print("Per seed: caution (median trigger / RAW; low = waters early) and rewards")
    print(data.sort_values(["agent", "trigger_raw"]).round(2).to_string(index=False))

    print("\nSpearman(caution, reward): NEGATIVE = more cautious agents score better")
    print(f"{'agents':16s} | {'home FAO-56':>14s} | " + " | ".join(
        f"{s + ' ' + m:>18s}" for m in ["zero-shot", "fine-tuned"] for s in ["Leuven", "Nicosia", "Seville"]))
    groups = {"A (10 seeds)": data[data.agent == "A"],
              "informed (10)": data[data.agent == "informed"],
              "both (20)": data}
    for name, g in groups.items():
        cells = []
        for col in ["home", "leuven_zeroshot", "nicosia_zeroshot", "seville_zeroshot",
                    "leuven_finetune", "nicosia_finetune", "seville_finetune"]:
            r, p = spearmanr(g.trigger_raw, g[col])
            cells.append(f"{r:+.2f} (p={p:.1g})")
        print(f"{name:16s} | {cells[0]:>14s} | " + " | ".join(f"{c:>18s}" for c in cells[1:]))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True)
    panels = [("home", "home: FAO-56 (trained here)"),
              ("nicosia_zeroshot", "Nicosia, AquaCrop zero-shot"),
              ("nicosia_finetune", "Nicosia, AquaCrop fine-tuned")]
    for ax, (col, title) in zip(axes, panels):
        for agent in ["A", "informed"]:
            g = data[data.agent == agent]
            ax.scatter(g.trigger_raw, g[col], s=36, color=COLORS[agent], label=agent,
                       edgecolor="white", linewidth=1)
        r, _ = spearmanr(data.trigger_raw, data[col])
        ax.set_title(f"{title}\nSpearman (20 agents) = {r:+.2f}", fontsize=10)
        ax.set_xlabel("learned trigger / RAW  (low = waters early)")
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("reward per season (higher = better)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/caution_transfer.png", dpi=200)
    plt.close(fig)
    print(f"\nfigure: {OUT}/caution_transfer.png")


if __name__ == "__main__":
    main()
