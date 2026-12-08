"""NOISY-SENSOR COPY of agents/xai/caution_intervention.py (uses agents/noise/transfer_aquacrop.py, default
SENSOR_NOISE = 0.002; results in results/noise0002/). The original script is not touched.

Causal test: does making the SAME trained agent more cautious make it transfer better?

Intervention ("caution offset" δ): the agent is shown a moisture reading δ mm drier than the real
one (θ_shown = θ - δ / 600 mm). Its soil-water deficit looks δ mm larger, so it waters earlier.
Nothing is retrained; the simulators are unchanged; only what the agent sees is shifted.

Prediction if caution CAUSES robustness:
  - FAO-56 (home): reward stays the same or drops with δ (water wasted)
  - AquaCrop zero-shot: reward rises with δ (at least for small δ)
  - the least cautious agents gain most

Agents: A and informed, real-weather FAO-56 models (10 seeds), unchanged.
Test set: first N_SOILS unseen test soils x test years 2016-2023 x Leuven / Nicosia / Seville.

Run from the repo root (~1.5 h with 10 seeds):
  python -m agents.noise.caution_intervention
  python -m agents.noise.caution_intervention 0          # quick test, 1 seed
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from simulator.fao56 import CropParams
from simulator.irrigation_env import IrrigationEnv
from simulator.soils import make_soils
from simulator.weather import load_seasons
from agents.noise.transfer_aquacrop import (RESULTS, FAO_CKPT, PLANTING, TEST_YEARS, VARIANTS, build_test_data,
                                      evaluate_policy)

SEEDS = list(range(10))
OFFSETS_MM = [0, 5, 10, 15, 20]
N_SOILS = 10
ROOT_MM = 600.0
AGENTS = {"start": "A", "informed": "informed"}
T_95 = {1: float("nan"), 2: 12.706, 3: 4.303, 5: 2.776, 10: 2.262}
OUT = f"{RESULTS}/caution"
COLORS = {"A": "#257de0", "informed": "#f47230"}   # validated categorical slots 1-2

START = time.time()


def log(msg):
    print(f"[{(time.time() - START) / 60:.1f} min] {msg}", flush=True)


def cautious_policy(model, offset_mm):
    """The trained policy, but shown a reading offset_mm drier than the real one."""
    shift = offset_mm / ROOT_MM / 0.5        # observation[0] is θ / 0.5

    def policy(obs):
        shown = np.array(obs, dtype=np.float32, copy=True)
        shown[0] = max(shown[0] - shift, 0.0)
        return int(model.predict(shown, deterministic=True)[0])
    return policy


def evaluate_fao(policy, flags, soils, seasons_by_site):
    results = {}
    for site, seasons in seasons_by_site.items():
        rewards, water, stressed, episode = [], [], [], 0
        for soil in soils:
            for season in seasons:
                env = IrrigationEnv([soil], [season], **flags)
                obs, _ = env.reset(seed=episode)
                episode += 1
                total, irr, days, done = 0.0, 0.0, 0, False
                while not done:
                    obs, r, terminated, truncated, info = env.step(policy(obs))
                    total += r
                    irr += info["irrigation"]
                    days += info["ks"] < 1.0
                    done = terminated or truncated
                rewards.append(total)
                water.append(irr)
                stressed.append(days)
        results[site] = {"reward": float(np.mean(rewards)), "irrigation": float(np.mean(water)),
                         "stressed": float(np.mean(stressed))}
    return results


def ci(values):
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float("nan")
    return T_95.get(len(v), 2.262) * v.std(ddof=1) / np.sqrt(len(v))


def main():
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else SEEDS
    os.makedirs(OUT, exist_ok=True)
    L = CropParams().season_length
    fao_soils = make_soils(20, seed=1000)[:N_SOILS]
    fao_seasons = {site: load_seasons(site, TEST_YEARS, start, L) for site, start in PLANTING.items()}
    aqua_soils, aqua_weather = build_test_data(L, N_SOILS)

    rows = []
    for seed in seeds:
        for variant, label in AGENTS.items():
            flags = VARIANTS[variant]
            model = PPO.load(FAO_CKPT.format(variant=variant, seed=seed))
            for offset in OFFSETS_MM:
                policy = cautious_policy(model, offset)
                for world, res in [("FAO-56", evaluate_fao(policy, flags, fao_soils, fao_seasons)),
                                   ("AquaCrop", evaluate_policy(policy, aqua_soils, aqua_weather, flags, L))]:
                    for site, r in res.items():
                        rows.append({"agent": label, "seed": seed, "offset_mm": offset, "world": world,
                                     "site": site, "reward": r["reward"], "irrigation": r["irrigation"],
                                     "stressed": r["stressed"]})
                log(f"{label}, seed {seed}, offset {offset} mm done")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/caution_intervention.csv", index=False)
    analyze(df, seeds)


def analyze(df, seeds):
    # change vs. no offset, per agent / seed / world / site (paired: same agent, same days)
    keys = ["agent", "seed", "world", "site"]
    base = df[df.offset_mm == 0][keys + ["reward"]].rename(columns={"reward": "reward0"})
    df = df.merge(base, on=keys)
    df["change"] = df.reward - df.reward0

    print(f"\n=== Effect of a caution offset on the SAME trained agents ({len(seeds)} seeds, "
          f"{N_SOILS} unseen soils x 8 test years per site) ===")
    print("reward change vs. offset 0 (mean, [95% CI], seeds improved); positive = better")
    for world in ["FAO-56", "AquaCrop"]:
        for label in AGENTS.values():
            print(f"\n{world} | {label}")
            print(f"{'site':8s} | " + " | ".join(f"{f'+{o} mm':>22s}" for o in OFFSETS_MM[1:]))
            for site in list(PLANTING):
                cells = []
                for offset in OFFSETS_MM[1:]:
                    g = df[(df.world == world) & (df.agent == label) & (df.site == site)
                           & (df.offset_mm == offset)].change
                    cells.append(f"{g.mean():+6.2f} [±{ci(g):4.2f}] {int((g > 0).sum())}/{len(g)}")
                print(f"{site:8s} | " + " | ".join(f"{c:>22s}" for c in cells))

    print("\nirrigation (mm) and stressed days, mean over seeds")
    summary = (df.groupby(["world", "agent", "site", "offset_mm"])[["reward", "irrigation", "stressed"]]
               .mean().round(2).unstack("offset_mm"))
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(summary)

    # does the least cautious agent gain most? (gain at +10 mm in the hot sites vs. its own reward at 0)
    hot = df[(df.world == "AquaCrop") & df.site.isin(["nicosia", "seville"])]
    at0 = hot[hot.offset_mm == 0].groupby(["agent", "seed"]).reward.mean()
    gain = hot[hot.offset_mm == 10].groupby(["agent", "seed"]).change.mean()
    from scipy.stats import spearmanr
    r, p = spearmanr(at0, gain.loc[at0.index])
    print(f"\nAquaCrop hot sites: Spearman(reward without offset, gain at +10 mm) = {r:+.2f} (p = {p:.1g})")
    print("(negative = the agents that transferred worst gain most from extra caution)")

    # figure: reward change vs offset, home vs AquaCrop hot sites
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    panels = [("FAO-56", ["leuven", "nicosia", "seville"], "home: FAO-56 (all sites)"),
              ("AquaCrop", ["nicosia", "seville"], "AquaCrop zero-shot (Nicosia + Seville)")]
    for ax, (world, sites, title) in zip(axes, panels):
        for label in AGENTS.values():
            g = (df[(df.world == world) & (df.agent == label) & df.site.isin(sites)]
                 .groupby(["seed", "offset_mm"]).change.mean().unstack("offset_mm"))
            means = g.mean().to_numpy()
            errs = [ci(g[o]) for o in OFFSETS_MM]
            ax.errorbar(OFFSETS_MM, means, yerr=errs, color=COLORS[label], marker="o", markersize=6,
                        linewidth=2, capsize=3, label=label)
        ax.axhline(0, color="#999999", linewidth=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("caution offset: reading shown drier by (mm)")
        ax.set_xticks(OFFSETS_MM)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("reward change vs. no offset (higher = better)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/caution_intervention.png", dpi=200)
    plt.close(fig)
    log(f"done; files in {OUT}/")


if __name__ == "__main__":
    main()
