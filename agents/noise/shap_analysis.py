"""NOISY-SENSOR COPY of agents/xai/shap_analysis.py (uses agents/noise/transfer_aquacrop.py, default
SENSOR_NOISE = 0.002; results in results/noise0002/). The original script is not touched.

SHAP analysis of the irrigation agents (real-weather models, A and informed).

What is explained: the EXPECTED IRRIGATION (mm) the agent would apply on a day,
  sum over actions of  P(action | observation) x dose(action).
One number per day, in mm, so SHAP values are "mm more / less irrigation because of this input".

Part 1 - transfer (what does each agent rely on, and how does that change?):
  home      : FAO-56 model on FAO-56 test days
  zero-shot : FAO-56 model on AquaCrop test days
  fine-tuned: AquaCrop-fine-tuned model on THE SAME AquaCrop days
  -> share of the total |SHAP| per input, for A and for informed, mean +- std over seeds.

Part 2 - does A rediscover the FAO-56 water deficit (A - theta)?
  a) invariance test: shift theta and A together by +0.02 (deficit unchanged) vs shift
     theta alone by +0.02. If the agent uses the deficit, the joint shift barely matters.
  b) expected irrigation per deficit bin (mm below the day-0 reading), compared with the
     mean readily available water of the test soils (where FAO-56 says stress starts).

Run from the repo root (5 seeds by default, ~20-30 min):
  python -m agents.noise.shap_analysis
  python -m agents.noise.shap_analysis 0,1        # quick test with 2 seeds
Outputs: results/shap/*.csv, results/shap/*.png, and tables printed to the terminal.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import shap
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from simulator.fao56 import CropParams
from simulator.irrigation_env import IrrigationEnv
from simulator.soils import make_soils
from simulator.weather import load_seasons
from simulator.aquacrop_irrigation_env import AquacropIrrigationEnv
from agents.noise.transfer_aquacrop import (RESULTS, FAO_CKPT, AQUA_CKPT, PLANTING, TEST_YEARS, VARIANTS,
                                      build_test_data)

SEEDS = [0, 1, 2, 3, 4]
N_EPISODES = 30        # test episodes per condition used to collect days
N_EXPLAIN = 300        # days explained per condition
N_BACKGROUND = 100     # background days (the "average day" SHAP compares against)
OUT = f"{RESULTS}/shap"
LEVELS = np.array(IrrigationEnv.IRRIGATION_LEVELS, dtype=np.float32)

BASE_NAMES = ["moisture θ", "ET0", "rain today", "rain tomorrow", "season progress"]
NAMES = {
    "start": BASE_NAMES + ["A (day-0 moisture)"],
    "informed": BASE_NAMES + ["wilting point", "field capacity", "drain rate"],
}
LABELS = {"start": "A", "informed": "informed"}
CONDITIONS = ["home (FAO-56)", "AquaCrop zero-shot", "AquaCrop fine-tuned"]
COLORS = ["#257de0", "#f47230", "#00b894"]   # validated categorical slots 1-3

START = time.time()


def log(msg):
    print(f"[{(time.time() - START) / 60:.1f} min] {msg}", flush=True)


# ---------------------------------------------------------------------------
# the function SHAP explains
# ---------------------------------------------------------------------------
def expected_irrigation(model):
    levels = torch.as_tensor(LEVELS, device=model.device)

    def f(X):
        out = []
        X = np.asarray(X, dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(X), 65536):
                obs = torch.as_tensor(X[i:i + 65536], device=model.device)
                probs = model.policy.get_distribution(obs).distribution.probs
                out.append((probs * levels).sum(dim=1).cpu().numpy())
        return np.concatenate(out)
    return f


def policy_of(model):
    return lambda obs: int(model.predict(obs, deterministic=True)[0])


# ---------------------------------------------------------------------------
# collecting the days the agent actually visits
# ---------------------------------------------------------------------------
def fao_days(model, flags, soils, seasons, rng):
    days = []
    for k in rng.choice(len(soils) * len(seasons), size=N_EPISODES, replace=False):
        soil, season = soils[k // len(seasons)], seasons[k % len(seasons)]
        env = IrrigationEnv([soil], [season], **flags)
        obs, _ = env.reset(seed=int(k))
        done = False
        while not done:
            days.append(obs)
            obs, _, terminated, truncated, _ = env.step(policy_of(model)(obs))
            done = terminated or truncated
    return np.array(days, dtype=np.float32)


def aquacrop_days(policies, flags, soils, seasons, rng):
    """Days from AquaCrop episodes; episodes are split evenly over the given policies, so
    zero-shot and fine-tuned models can be explained on the same mix of days."""
    days, L = [], CropParams().season_length
    picks = rng.choice(len(soils) * len(seasons), size=N_EPISODES, replace=False)
    for i, k in enumerate(picks):
        policy = policies[i % len(policies)]
        soil, season = soils[k % len(soils)], seasons[k // len(soils)]
        env = AquacropIrrigationEnv([soil], [season], season_length=L, **flags)
        obs, _ = env.reset(seed=int(k))
        done = False
        while not done:
            days.append(obs)
            obs, _, done, _, _ = env.step(policy(obs))
        env.close()
    return np.array(days, dtype=np.float32)


def subsample(X, n, rng):
    return X[rng.choice(len(X), size=min(n, len(X)), replace=False)]


def shap_values(model, days, rng, names):
    background = subsample(days, N_BACKGROUND, rng)
    explain = subsample(days, N_EXPLAIN, rng)
    masker = shap.maskers.Independent(background, max_samples=N_BACKGROUND)
    explainer = shap.Explainer(expected_irrigation(model), masker, algorithm="exact",
                               feature_names=names)
    return explain, explainer(explain).values


def shares(values):
    mean_abs = np.abs(values).mean(axis=0)
    return 100 * mean_abs / mean_abs.sum()


# ---------------------------------------------------------------------------
# Part 2: deficit tests for A
# ---------------------------------------------------------------------------
def deficit_test(model, days, delta=0.02):
    """Mean change in expected irrigation (mm) when theta alone, A alone, or both move by
    +delta (obs are scaled by 0.5, so the obs shift is delta / 0.5)."""
    f = expected_irrigation(model)
    base = f(days)
    shifted = {}
    for name, cols in {"θ only": [0], "A only": [5], "θ and A together": [0, 5]}.items():
        X = days.copy()
        X[:, cols] += delta / 0.5
        shifted[name] = float(np.mean(np.abs(f(X) - base)))
    return shifted


def deficit_curve(model, days, bins):
    f = expected_irrigation(model)
    deficit_mm = (days[:, 5] - days[:, 0]) * 0.5 * 600.0
    irrigation = f(days)
    idx = np.digitize(deficit_mm, bins)
    return [float(irrigation[idx == i].mean()) if np.any(idx == i) else float("nan")
            for i in range(1, len(bins))]


# ---------------------------------------------------------------------------
def main():
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else SEEDS
    os.makedirs(OUT, exist_ok=True)
    L = CropParams().season_length
    fao_soils = make_soils(20, seed=1000)
    fao_seasons = [s for site, start in PLANTING.items()
                   for s in load_seasons(site, TEST_YEARS, start, L)]
    aqua_soils, aqua_weather = build_test_data(L)
    aqua_seasons = [w for seasons in aqua_weather.values() for w in seasons]
    mean_raw = float(np.mean([s.raw for s in fao_soils]))

    rows, deficit_rows, curve_rows, dependence = [], [], [], {}
    bins = np.array([-1000, 0, 10, 20, 30, 40, 50, 60, 80, 1000], dtype=float)
    bin_names = ["< 0", "0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60-80", "> 80"]

    for seed in seeds:
        for variant in ["start", "informed"]:
            flags, names = VARIANTS[variant], NAMES[variant]
            home = PPO.load(FAO_CKPT.format(variant=variant, seed=seed))
            tuned_path = AQUA_CKPT.format(variant=variant, mode="finetune", seed=seed)
            if not os.path.exists(tuned_path + ".zip"):
                print(f"[skip] {variant} seed {seed}: {tuned_path}.zip not found")
                continue
            tuned = PPO.load(tuned_path)
            rng = np.random.default_rng(seed)

            fao_X = fao_days(home, flags, fao_soils, fao_seasons, rng)
            aqua_X = aquacrop_days([policy_of(home), policy_of(tuned)], flags,
                                   aqua_soils, aqua_seasons, rng)
            results = {
                CONDITIONS[0]: shap_values(home, fao_X, rng, names),
                CONDITIONS[1]: shap_values(home, aqua_X, rng, names),
                CONDITIONS[2]: shap_values(tuned, aqua_X, rng, names),
            }
            for condition, (X, values) in results.items():
                for name, share in zip(names, shares(values)):
                    rows.append({"agent": LABELS[variant], "seed": seed, "condition": condition,
                                 "input": name, "share": share})
            log(f"{LABELS[variant]}, seed {seed}: SHAP done "
                f"({len(fao_X)} FAO-56 days, {len(aqua_X)} AquaCrop days)")

            if variant == "start":
                for condition, (model, X) in {CONDITIONS[0]: (home, fao_X),
                                              CONDITIONS[2]: (tuned, aqua_X)}.items():
                    for test, change in deficit_test(model, X).items():
                        deficit_rows.append({"seed": seed, "condition": condition,
                                             "shift": test, "change_mm": change})
                    for b, value in zip(bin_names, deficit_curve(model, X, bins)):
                        curve_rows.append({"seed": seed, "condition": condition,
                                           "deficit_mm": b, "irrigation_mm": value})
                if seed == seeds[0]:
                    dependence = {"X": results[CONDITIONS[0]][0], "values": results[CONDITIONS[0]][1]}

    shares_df = pd.DataFrame(rows)
    deficit_df = pd.DataFrame(deficit_rows)
    curve_df = pd.DataFrame(curve_rows)
    shares_df.to_csv(f"{OUT}/shap_shares.csv", index=False)
    deficit_df.to_csv(f"{OUT}/deficit_test.csv", index=False)
    curve_df.to_csv(f"{OUT}/deficit_curve.csv", index=False)

    # ---- tables ----
    print("\n=== Part 1: share of total |SHAP| per input (%), mean +- std over seeds ===")
    for agent in ["A", "informed"]:
        sub = shares_df[shares_df.agent == agent]
        if sub.empty:
            continue
        table = sub.groupby(["input", "condition"]).share.agg(["mean", "std"]).unstack("condition")
        print(f"\n{agent}")
        print(f"{'input':22s} | " + " | ".join(f"{c:>21s}" for c in CONDITIONS))
        for name in NAMES["start" if agent == "A" else "informed"]:
            cells = [f"{table.loc[name, ('mean', c)]:12.1f} +- {table.loc[name, ('std', c)]:4.1f}"
                     for c in CONDITIONS]
            print(f"{name:22s} | " + " | ".join(cells))

    print("\n=== Part 2a: does A use the deficit (A - θ)? mean change in expected irrigation (mm) ===")
    print("(if the agent uses the deficit: 'θ and A together' ≈ 0, while 'θ only' and 'A only' are large)")
    print(deficit_df.groupby(["condition", "shift"]).change_mm.agg(["mean", "std"]).round(2))

    print(f"\n=== Part 2b: expected irrigation (mm/day) per deficit = (A - θ) x 600 mm ===")
    print(f"(mean readily available water of the test soils, where FAO-56 stress starts: {mean_raw:.0f} mm)")
    print(curve_df.groupby(["deficit_mm", "condition"], sort=False).irrigation_mm.mean()
          .unstack("condition").reindex(bin_names).round(1))

    # ---- figures ----
    for agent, variant in [("A", "start"), ("informed", "informed")]:
        sub = shares_df[shares_df.agent == agent]
        if sub.empty:
            continue
        names = NAMES[variant]
        fig, ax = plt.subplots(figsize=(8, 0.55 * len(names) + 1.5))
        height = 0.8 / len(CONDITIONS)
        for i, (condition, color) in enumerate(zip(CONDITIONS, COLORS)):
            g = sub[sub.condition == condition].groupby("input").share
            y = np.arange(len(names)) + (i - 1) * height
            ax.barh(y, [g.mean()[n] for n in names], height=height * 0.9,
                    xerr=[g.std()[n] for n in names], color=color, label=condition,
                    error_kw={"elinewidth": 1, "ecolor": "#555555"})
        ax.set_yticks(np.arange(len(names)), names)
        ax.invert_yaxis()
        ax.set_xlabel("share of total |SHAP| on expected irrigation (%)")
        ax.set_title(f"What the {agent} agent relies on")
        ax.grid(axis="x", color="#e5e5e5")
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(f"{OUT}/shap_shares_{agent}.png", dpi=200)
        plt.close(fig)

    if dependence:
        X, values = dependence["X"], dependence["values"]
        theta, start = X[:, 0] * 0.5, X[:, 5] * 0.5
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, x, v, title in [(axes[0], theta, values[:, 0], "moisture θ today"),
                                (axes[1], start, values[:, 5], "A (moisture on day 0)")]:
            ax.scatter(x, v, s=10, color=COLORS[0], alpha=0.6)
            ax.axhline(0, color="#999999", linewidth=1)
            ax.set_xlabel(f"{title} (m³/m³)")
            ax.set_title(title)
            for side in ["top", "right"]:
                ax.spines[side].set_visible(False)
        axes[0].set_ylabel("SHAP value (mm of irrigation)")
        fig.suptitle(f"A agent, FAO-56, seed {seeds[0]}: opposite effects of θ and A")
        fig.tight_layout()
        fig.savefig(f"{OUT}/shap_dependence_A.png", dpi=200)
        plt.close(fig)

    log(f"done; files in {OUT}/")


if __name__ == "__main__":
    main()
