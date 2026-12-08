"""NOISY-SENSOR COPY of agents/xai/soil_trigger.py (uses agents/noise/transfer_aquacrop.py, default
SENSOR_NOISE = 0.002; results in results/noise0002/). The original script is not touched.

Does the agent learn a SOIL-SPECIFIC irrigation trigger from one sensor reading?
And does what a single reading cannot know explain the remaining gap to the informed agent?

Agronomy: irrigate when the deficit (field capacity - moisture) reaches the readily available
water RAW = p x (fc - wp) x root depth. RAW differs per soil and needs BOTH fc and wp.
The A agent only knows fc (its day-0 reading); the informed agent knows fc and wp.

Part 1 - learned trigger (policy probing, no episodes needed):
  For each of 300 new soils, put the agent at field capacity minus a deficit d (0, 1, 2, ... mm,
  dry weather, ET0 = 5 mm, season progress 0.3 / 0.5 / 0.7) and find the deficit at which its
  expected irrigation reaches half of its maximum. That is the agent's own trigger for that soil.
  -> correlation of the trigger with the soil's true RAW, for A and informed, vs the CEILING:
     how well RAW can be predicted from fc alone (the most a single reading can know).

Part 2 - is the remaining gap the part of RAW one reading cannot see?
  residual = true RAW - best prediction of RAW from fc (fitted on 5000 generated soils).
  For 100 soils, play real test seasons with A and informed (10 seeds) and correlate
  the per-soil gap (informed - A reward) with |residual|, and A's stressed days with the residual.

Run from the repo root (~10-20 min):
  python -m agents.noise.soil_trigger
  python -m agents.noise.soil_trigger 0,1        # quick test with 2 seeds
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from simulator.fao56 import CropParams
from simulator.irrigation_env import IrrigationEnv
from simulator.soils import make_soils
from simulator.weather import load_seasons
from agents.noise.transfer_aquacrop import RESULTS, FAO_CKPT, PLANTING, TEST_YEARS, VARIANTS

SEEDS = list(range(10))
ROOT_MM = 600.0
LEVELS = np.array(IrrigationEnv.IRRIGATION_LEVELS, dtype=np.float32)
PROBE_ET0 = 5.0
PROBE_PROGRESS = [0.3, 0.5, 0.7]
N_PROBE_SOILS = 300
N_EVAL_SOILS = 100
SEASONS_PER_SITE = 2
OUT = f"{RESULTS}/shap"
COLORS = {"A": "#257de0", "informed": "#f47230"}   # validated categorical slots 1-2

START = time.time()


def log(msg):
    print(f"[{(time.time() - START) / 60:.1f} min] {msg}", flush=True)


def expected_irrigation(model, X):
    with torch.no_grad():
        obs = torch.as_tensor(np.asarray(X, dtype=np.float32), device=model.device)
        probs = model.policy.get_distribution(obs).distribution.probs
        return (probs * torch.as_tensor(LEVELS, device=model.device)).sum(dim=1).cpu().numpy()


def probe_obs(variant, soil, deficits_mm, progress):
    theta = soil.theta_fc - deficits_mm / ROOT_MM
    n = len(deficits_mm)
    base = np.stack([theta / 0.5, np.full(n, PROBE_ET0 / 10), np.zeros(n), np.zeros(n),
                     np.full(n, progress)], axis=1)
    if variant == "start":
        extra = np.full((n, 1), min(soil.theta_fc / 0.5, 1.0))
    else:
        extra = np.tile([soil.theta_wp / 0.5, soil.theta_fc / 0.5, soil.drain_rate], (n, 1))
    return np.concatenate([base, extra], axis=1).astype(np.float32)


def learned_trigger(model, variant, soil):
    """Deficit (mm) at which expected irrigation first reaches half its maximum, averaged
    over the probe contexts. Only deficits above the wilting point are probed."""
    deficits = np.arange(0.0, (soil.theta_fc - soil.theta_wp) * ROOT_MM, 1.0)
    triggers = []
    for progress in PROBE_PROGRESS:
        irr = expected_irrigation(model, probe_obs(variant, soil, deficits, progress))
        if irr.max() < 1.0:
            continue
        triggers.append(deficits[np.argmax(irr >= 0.5 * irr.max())])
    return float(np.mean(triggers)) if triggers else float("nan")


def fit_raw_from_fc():
    """Best prediction of RAW from fc alone (quadratic fit on many generated soils), plus the
    spread of RAW among soils with a similar fc (20 fc bins)."""
    soils = make_soils(5000, seed=3000)
    fc = np.array([s.theta_fc for s in soils])
    raw = np.array([s.raw for s in soils])
    coef = np.polyfit(fc, raw, 2)
    edges = np.quantile(fc, np.linspace(0, 1, 21))
    bins = [raw[(fc >= lo) & (fc <= hi)] for lo, hi in zip(edges[:-1], edges[1:])]

    def percentile_of(fc_value, value):
        """Where `value` falls (0-100) among the RAW of soils with this fc."""
        b = int(np.clip(np.searchsorted(edges, fc_value) - 1, 0, len(bins) - 1))
        return 100.0 * float(np.mean(bins[b] <= value))
    return (lambda x: np.polyval(coef, x)), percentile_of


def play(model, flags, soil, seasons, seed0):
    rewards, stressed, water, drained = [], [], [], []
    for i, season in enumerate(seasons):
        env = IrrigationEnv([soil], [season], **flags)
        obs, _ = env.reset(seed=seed0 + i)
        total, days, irr, drain, done = 0.0, 0, 0.0, 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(int(action))
            total += r
            days += info["ks"] < 1.0
            irr += info["irrigation"]
            drain += info["drainage"]
            done = terminated or truncated
        rewards.append(total)
        stressed.append(days)
        water.append(irr)
        drained.append(drain)
    return float(np.mean(rewards)), float(np.mean(stressed)), float(np.mean(water)), float(np.mean(drained))


def main():
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else SEEDS
    os.makedirs(OUT, exist_ok=True)
    predict_raw, percentile_of = fit_raw_from_fc()

    # ---------------- Part 1: learned triggers ----------------
    probe_soils = make_soils(N_PROBE_SOILS, seed=2000)
    raw = np.array([s.raw for s in probe_soils])
    fc = np.array([s.theta_fc for s in probe_soils])
    ceiling = pearsonr(predict_raw(fc), raw)[0]

    trig_rows = []
    for seed in seeds:
        for variant, label in [("start", "A"), ("informed", "informed")]:
            model = PPO.load(FAO_CKPT.format(variant=variant, seed=seed))
            for k, soil in enumerate(probe_soils):
                trig_rows.append({"seed": seed, "agent": label, "soil": k, "raw": soil.raw,
                                  "fc": soil.theta_fc, "trigger": learned_trigger(model, variant, soil)})
        log(f"probing done, seed {seed}")
    trig = pd.DataFrame(trig_rows)
    trig.to_csv(f"{OUT}/soil_trigger.csv", index=False)

    print("\n=== Part 1: does the agent wait longer on soils that store more water? ===")
    print(f"(probe: dry day, ET0 {PROBE_ET0} mm, {N_PROBE_SOILS} new soils; trigger = deficit where "
          f"expected irrigation reaches half its maximum)")
    print(f"CEILING - best possible correlation with RAW knowing only fc: r = {ceiling:.2f}")
    print(f"{'agent':10s} | r(trigger, RAW) | r(trigger, fc) | trigger / RAW | soils with a trigger")
    for label in ["A", "informed"]:
        per_seed = []
        for seed in seeds:
            g = trig[(trig.agent == label) & (trig.seed == seed)].dropna()
            per_seed.append((pearsonr(g.trigger, g.raw)[0], pearsonr(g.trigger, g.fc)[0],
                             np.median(g.trigger / g.raw), len(g) / N_PROBE_SOILS))
        p = np.array(per_seed)
        print(f"{label:10s} | {p[:, 0].mean():6.2f} +- {p[:, 0].std():4.2f} | "
              f"{p[:, 1].mean():5.2f} +- {p[:, 1].std():4.2f} | {p[:, 2].mean():6.2f} +- {p[:, 2].std():4.2f} "
              f"| {100 * p[:, 3].mean():5.0f}%")
    print("(for A, r(trigger, fc) = 1 by construction: fc is its only soil input)")

    g = trig[trig.agent == "A"].dropna()
    pct = np.array([percentile_of(f, t) for f, t in zip(g.fc, g.trigger)])
    per_seed_pct = [np.median(pct[(g.seed == sd).to_numpy()]) for sd in seeds]
    print(f"\nA's trigger as a percentile of the RAW of soils with the same fc: "
          f"median {np.mean(per_seed_pct):.0f} +- {np.std(per_seed_pct):.0f}")
    print("(50 = waters for the average soil with that reading; low = waters as if its soil "
          "stores little, i.e. plays safe against the soils it cannot tell apart)")

    # ---------------- Part 2: what one reading cannot know ----------------
    L = CropParams().season_length
    rng = np.random.default_rng(0)
    seasons = []
    for site, start in PLANTING.items():
        site_seasons = load_seasons(site, TEST_YEARS, start, L)
        seasons += [site_seasons[i] for i in rng.choice(len(site_seasons), SEASONS_PER_SITE, replace=False)]
    eval_soils = probe_soils[:N_EVAL_SOILS]

    eval_rows = []
    for seed in seeds:
        models = {"A": (PPO.load(FAO_CKPT.format(variant="start", seed=seed)), VARIANTS["start"]),
                  "informed": (PPO.load(FAO_CKPT.format(variant="informed", seed=seed)), VARIANTS["informed"])}
        for k, soil in enumerate(eval_soils):
            row = {"seed": seed, "soil": k, "raw": soil.raw, "fc": soil.theta_fc,
                   "residual": soil.raw - float(predict_raw(soil.theta_fc))}
            for label, (model, flags) in models.items():
                (row[f"reward_{label}"], row[f"stressed_{label}"], row[f"irrigation_{label}"],
                 row[f"drainage_{label}"]) = play(model, flags, soil, seasons, 1000 * k)
            eval_rows.append(row)
        log(f"episodes done, seed {seed}")
    ev = pd.DataFrame(eval_rows)
    ev.to_csv(f"{OUT}/soil_gap.csv", index=False)

    per_soil = ev.groupby("soil").mean(numeric_only=True)
    per_soil["gap"] = per_soil.reward_informed - per_soil.reward_A
    r_gap, p_gap = spearmanr(np.abs(per_soil.residual), per_soil.gap)
    r_stress, p_stress = spearmanr(per_soil.residual, per_soil.stressed_A)
    r_gap_raw, p_gap_raw = spearmanr(per_soil.raw, per_soil.gap)
    print("\n=== Part 2: is the remaining gap what one reading cannot know? ===")
    print(f"({N_EVAL_SOILS} soils x {len(seasons)} real test seasons x {len(seeds)} seeds; "
          f"residual = true RAW - RAW predicted from fc)")
    print(f"mean gap informed - A: {per_soil.gap.mean():.2f} reward points per season")
    print(f"Spearman(|residual|, gap)               = {r_gap:+.2f}  (p = {p_gap:.1g})")
    print(f"Spearman(residual, A's stressed days)   = {r_stress:+.2f}  (p = {p_stress:.1g})")
    print(f"control: Spearman(RAW itself, gap)      = {r_gap_raw:+.2f}  (p = {p_gap_raw:.1g})")
    q = pd.qcut(np.abs(per_soil.residual), 4, labels=["smallest 25%", "25-50%", "50-75%", "largest 25%"])
    print("\ngap by |residual| quartile (how wrong a single reading is about the soil's storage):")
    print(per_soil.groupby(q, observed=True)[["gap", "stressed_A", "stressed_informed"]].mean().round(2))

    per_soil["extra_irrigation"] = per_soil.irrigation_A - per_soil.irrigation_informed
    per_soil["extra_drainage"] = per_soil.drainage_A - per_soil.drainage_informed
    r_irr, p_irr = spearmanr(per_soil.raw, per_soil.extra_irrigation)
    print(f"\nSpearman(RAW, A's extra irrigation vs informed) = {r_irr:+.2f}  (p = {p_irr:.1g})")
    t = pd.qcut(per_soil.raw, 3, labels=["low RAW", "medium RAW", "high RAW"])
    print("by the soil's true RAW (what the gap consists of):")
    print(per_soil.groupby(t, observed=True)[["gap", "extra_irrigation", "extra_drainage",
                                              "stressed_A", "stressed_informed"]].mean().round(2))

    # ---------------- figures ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    seed0 = trig[trig.seed == seeds[0]].dropna()
    for ax, label in zip(axes, ["A", "informed"]):
        g = seed0[seed0.agent == label]
        ax.scatter(g.raw, g.trigger, s=10, alpha=0.6, color=COLORS[label])
        lim = [0, max(seed0.raw.max(), seed0.trigger.max()) * 1.05]
        ax.plot(lim, lim, color="#999999", linewidth=1, linestyle="--")
        ax.text(lim[1] * 0.97, lim[1] * 0.92, "trigger = RAW", ha="right", color="#555555", fontsize=8)
        ax.set_title(f"{label}: r = {pearsonr(g.trigger, g.raw)[0]:.2f}")
        ax.set_xlabel("true readily available water RAW (mm)")
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("agent's learned trigger deficit (mm)")
    fig.suptitle(f"Learned irrigation trigger per soil (seed {seeds[0]}); "
                 f"best possible with fc only: r = {ceiling:.2f}")
    fig.tight_layout()
    fig.savefig(f"{OUT}/soil_trigger.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.scatter(np.abs(per_soil.residual), per_soil.gap, s=12, alpha=0.7, color=COLORS["A"])
    ax.axhline(0, color="#999999", linewidth=1)
    ax.set_xlabel("|RAW - RAW predicted from fc| (mm)\nwhat one reading cannot know about the soil")
    ax.set_ylabel("gap: informed - A (reward per season)")
    ax.set_title(f"Spearman = {r_gap:+.2f}")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/soil_gap.png", dpi=200)
    plt.close(fig)

    log(f"done; files in {OUT}/")


if __name__ == "__main__":
    main()
