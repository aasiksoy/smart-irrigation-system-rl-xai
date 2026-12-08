"""NOISY-SENSOR COPY of agents/transfer_aquacrop.py (default SENSOR_NOISE = 0.002).
Models and results go to their own *_noise0002 folders; the original script is not touched.

Transfer PPO agents from the FAO-56 IrrigationEnv to AquaCrop.

Agents: blind, informed, start (A), start_and_stress (A+B), the real-weather models of
agents/experiment_pipeline.py (10 seeds). Test set: the same 20 unseen soils (seed 1000) and
test years 2016-2023 for Leuven / Nicosia / Seville.

Run from repo root:
  # quick timing test first (1 seed, 2 soils)
  python -m agents.noise.transfer_aquacrop eval --seeds 0 --n_soils 2

  # main result: zero-shot transfer, all seeds (+ finetune/scratch models if they exist)
  python -m agents.noise.transfer_aquacrop eval

  # rule-based reference points
  python -m agents.noise.transfer_aquacrop baselines

  # optional: finetune a FAO-56 model on AquaCrop, or train from scratch on AquaCrop
  python -m agents.noise.transfer_aquacrop train --variant start --mode finetune --seed 0 --steps 100000

Modes
  zeroshot : FAO-56-trained checkpoint evaluated on AquaCrop untouched
  finetune : FAO-56-trained checkpoint, keep training on AquaCrop (lower LR)
  scratch  : fresh PPO trained only on AquaCrop (reference for the transfer gain)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from simulator.fao56 import CropParams
from simulator.soils import make_soils
from simulator.aquacrop_irrigation_env import AquacropIrrigationEnv, soil_from_params, make_weather_df

SEEDS = list(range(10))
T_95 = {1: float("nan"), 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 10: 2.262}
PLANTING = {"leuven": "05-01", "nicosia": "04-01", "seville": "04-15"}
TRAIN_YEARS = range(1990, 2016)
TEST_YEARS = range(2016, 2024)
TAIL_DAYS = 60       # AquaCrop ends at maturity/harvest, so give it weather beyond season_length
STRESS_KS = 0.99     # a day counts as stressed when Tr/TrPot < 0.99 (AquaCrop's ratio is rarely exactly 1)

# Sensor noise for the whole chain, set from the shell: SENSOR_NOISE=0.002 python -m ...
# 0 (default) = perfect sensor and the original folders; > 0 = noisy models and results in their own folders.
SENSOR_NOISE = float(os.environ.get("SENSOR_NOISE", "0.002"))
TAG = "" if SENSOR_NOISE == 0 else "_noise" + f"{SENSOR_NOISE:g}".replace(".", "")
RESULTS = "results" if SENSOR_NOISE == 0 else f"results/noise{TAG[len('_noise'):]}"

VARIANTS = {
    "blind": {},
    "informed": {"informed": True},
    "start": {"remember_start": True},
    "start_and_stress": {"remember_start": True, "stress_memory": True},
}
LABELS = {"blind": "blind", "informed": "informed", "start": "A", "start_and_stress": "A + B"}

# the 10-seed real-weather models from agents/experiment_pipeline.py (openmeteo)
if SENSOR_NOISE > 0:
    VARIANTS = {name: {**flags, "sensor_noise": SENSOR_NOISE} for name, flags in VARIANTS.items()}

FAO_CKPT = "checkpoints/pipeline_openmeteo" + TAG + "/ppo_mlp_{variant}_300k_seed{seed}"
AQUA_CKPT = "checkpoints/aquacrop_experiment" + TAG + "/ppo_{variant}_{mode}_seed{seed}"

START = time.time()


def log(msg):
    print(f"[{(time.time() - START) / 60:.1f} min] {msg}", flush=True)


# Data adapters
def load_aquacrop_weather(site, years, start_mmdd, season_length):
    df = pd.read_csv(f"data/weather_{site}.csv", parse_dates=["date"]).set_index("date")
    out = []
    for y in years:
        s = pd.Timestamp(f"{y}-{start_mmdd}")
        w = df.loc[s: s + pd.Timedelta(days=season_length + TAIL_DAYS - 1)]
        if len(w) < season_length:
            continue
        out.append(make_weather_df(w["rain"], w["et0"], w["tmin"], w["tmax"], s))
    return out


def to_aquacrop_soils(soils):
    # AquaCrop handles p as a crop property rather than a soil property.
    return [soil_from_params(s.theta_wp, s.theta_fc, s.theta_sat, s.drain_rate) for s in soils]


def build_train_data(season_length):
    soils = to_aquacrop_soils(make_soils(50, seed=0))   # same training soils as the FAO-56 models
    weather = [w for site, start in PLANTING.items()
               for w in load_aquacrop_weather(site, TRAIN_YEARS, start, season_length)]
    return soils, weather


def build_test_data(season_length, n_soils=20):
    soils = to_aquacrop_soils(make_soils(20, seed=1000)[:n_soils])   # same unseen soils as FAO-56 test
    weather = {site: load_aquacrop_weather(site, TEST_YEARS, start, season_length)
               for site, start in PLANTING.items()}
    return soils, weather


# Evaluation helpers
def run_episode(policy, env, seed):
    """policy(obs) -> action. Returns per-episode metrics."""
    obs, _ = env.reset(seed=seed)
    if hasattr(policy, "reset"):   # stateful baselines (e.g. fixed interval) restart each episode
        policy.reset()
    done, ret, stressed, drain, info = False, 0.0, 0, 0.0, {}
    while not done:
        obs, r, done, _, info = env.step(int(policy(obs)))
        ret += r
        stressed += info["ks"] < STRESS_KS
        drain += info["drainage"]
    result = {"reward": ret, "irrigation": info["irrigation_total"], "stressed": stressed,
              "drainage": drain, "yield": info.get("dry_yield", 0.0), "end_day": env.day,
              "detected": env.stress_seen}
    if env.stress_seen:
        result["false_alarm"] = float(env.detect_true_ks >= STRESS_KS)
        result["error"] = env.theta_stress - env.theta_stress_true
    return result


def evaluate_policy(policy, soils, weather_by_site, flags, season_length):
    """Returns {site: {metric: mean over all soil x season episodes}}."""
    results = {}
    for site, seasons in weather_by_site.items():
        rows, episode = [], 0
        for w in seasons:
            for soil in soils:
                env = AquacropIrrigationEnv([soil], [w], season_length=season_length, **flags)
                rows.append(run_episode(policy, env, seed=episode))
                episode += 1
                env.close()
        summary = {k: float(np.mean([r[k] for r in rows]))
                   for k in ["reward", "irrigation", "stressed", "drainage", "yield", "end_day", "detected"]}
        hits = [r for r in rows if "false_alarm" in r]
        summary["false_alarm"] = float(np.mean([r["false_alarm"] for r in hits])) if hits else float("nan")
        summary["error"] = float(np.mean([r["error"] for r in hits])) if hits else float("nan")
        summary["n"] = len(rows)
        results[site] = summary
    return results


def print_agent_table(mode, scores, sites):
    """scores: {variant: [per-seed {site: summary}]}. Gap closed against this mode's blind/informed."""
    for site in sites:
        print(f"\n=== {mode} | {site} (mean +- std over seeds) ===")
        print(f"{'agent':10s} | {'reward':>14s} | {'95% CI':>16s} | gap closed | irrig mm | stress d "
              f"| drain mm | yield t/ha | B: detected, false alarms, theta error")
        means = {v: np.mean([s[site]["reward"] for s in runs]) for v, runs in scores.items() if runs}
        for variant, runs in scores.items():
            if not runs:
                continue
            r = np.array([s[site]["reward"] for s in runs])
            half = T_95.get(len(r), 2.262) * r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else float("nan")
            if "blind" in means and "informed" in means and means["informed"] != means["blind"]:
                gap = f"{100 * (r.mean() - means['blind']) / (means['informed'] - means['blind']):9.0f}%"
            else:
                gap = f"{'-':>10s}"
            line = (f"{LABELS[variant]:10s} | {r.mean():6.2f} +- {r.std():4.2f} "
                    f"| [{r.mean() - half:6.2f}, {r.mean() + half:6.2f}] | {gap} "
                    f"| {np.mean([s[site]['irrigation'] for s in runs]):8.0f} "
                    f"| {np.mean([s[site]['stressed'] for s in runs]):8.1f} "
                    f"| {np.mean([s[site]['drainage'] for s in runs]):8.0f} "
                    f"| {np.mean([s[site]['yield'] for s in runs]):10.2f}")
            if VARIANTS[variant].get("stress_memory"):
                line += (f" | {100 * np.mean([s[site]['detected'] for s in runs]):3.0f}%, "
                         f"{100 * np.nanmean([s[site]['false_alarm'] for s in runs]):3.0f}%, "
                         f"{np.nanmean([s[site]['error'] for s in runs]):+.3f}")
            print(line)


def print_baseline_table(name, results):
    print(f"\n=== baseline / {name} ===")
    print(f"{'site':8s} | {'reward':>8s} | {'irrig mm':>8s} | {'stress d':>8s} | {'drain mm':>8s} "
          f"| {'yield t/ha':>10s} | {'end day':>7s} | n")
    for site, s in results.items():
        print(f"{site:8s} | {s['reward']:8.2f} | {s['irrigation']:8.0f} | {s['stressed']:8.1f} "
              f"| {s['drainage']:8.0f} | {s['yield']:10.2f} | {s['end_day']:7.0f} | {s['n']}")


# Baseline policies: policy(obs) -> action index. Use informed envs so obs holds wp/fc.
# Informed obs layout: [theta/0.5, et0/10, rain/50, rain_tmrw/50, progress, wp/0.5, fc/0.5, drain]
def zero_irrigation(obs):
    """Lower bound: never irrigate."""
    return 0


def daily_10mm(obs):
    """Wet upper bound: 10 mm every day (action 2). Wasteful but rarely water-stressed."""
    return 2


class FixedIntervalBaseline:
    """Timer baseline: `action` every `interval_days` days. Default: 5 mm every 3 days."""
    def __init__(self, interval_days=3, action=1):
        self.interval_days = interval_days
        self.action = action
        self.day = 0

    def reset(self):
        self.day = 0

    def __call__(self, obs):
        self.day += 1
        return self.action if (self.day % self.interval_days == 0) else 0


def threshold_20mm(obs, p=0.5):
    """Same threshold rule as agents/experiment_pipeline.py: knows the soil, irrigates
    20 mm whenever the moisture is below the stress threshold."""
    theta = obs[0] * 0.5
    wp, fc = obs[5] * 0.5, obs[6] * 0.5
    return 4 if theta < fc - p * (fc - wp) else 0


def threshold_refill(obs, p=0.5, root_depth_mm=600.0, levels=AquacropIrrigationEnv.IRRIGATION_LEVELS):
    """Agronomic rule: below the stress threshold, apply the dose closest to the deficit
    back to field capacity."""
    theta = obs[0] * 0.5
    wp, fc = obs[5] * 0.5, obs[6] * 0.5
    if theta >= fc - p * (fc - wp):
        return 0
    deficit_mm = (fc - theta) * root_depth_mm
    return int(np.argmin([abs(lv - deficit_mm) for lv in levels[1:]])) + 1


BASELINES = {
    "Zero irrigation": zero_irrigation,
    "Daily 10 mm": daily_10mm,
    "Fixed (5 mm every 3 days)": FixedIntervalBaseline(interval_days=3, action=1),
    "Threshold 20 mm (same as FAO-56 tables)": threshold_20mm,
    "Threshold refill to FC": threshold_refill,
}


# Subcommands
def cmd_train(args):
    flags = VARIANTS[args.variant]
    L = CropParams().season_length
    soils, weather = build_train_data(L)
    env = Monitor(AquacropIrrigationEnv(soils, weather, season_length=L,
                                        yield_weight=args.yield_weight, **flags))

    if args.mode == "scratch":
        model = PPO("MlpPolicy", env, verbose=1, seed=args.seed)
    else:
        src = FAO_CKPT.format(variant=args.variant, seed=args.seed)
        model = PPO.load(
            src, env=env, seed=args.seed,
            custom_objects={"observation_space": env.observation_space,
                            "action_space": env.action_space,
                            "learning_rate": 1e-4},
        )

    model.learn(total_timesteps=args.steps)
    out = AQUA_CKPT.format(variant=args.variant, mode=args.mode, seed=args.seed)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    model.save(out)
    print(f"Saved {out}")
    env.close()


def parse_seeds(text):
    return SEEDS if text is None else [int(s) for s in text.split(",")]


def cmd_eval(args):
    variants = [args.variant] if args.variant else list(VARIANTS)
    seeds = parse_seeds(args.seeds)
    L = CropParams().season_length
    soils, weather = build_test_data(L, args.n_soils)
    log(f"{len(soils)} test soils, " + ", ".join(f"{s} {len(w)} seasons" for s, w in weather.items()))

    paths = {"zeroshot": FAO_CKPT,
             "finetune": AQUA_CKPT.replace("{mode}", "finetune"),
             "scratch": AQUA_CKPT.replace("{mode}", "scratch")}
    for mode, template in paths.items():
        scores = {v: [] for v in variants}
        for seed in seeds:
            for variant in variants:
                path = template.format(variant=variant, seed=seed)
                if not os.path.exists(path + ".zip"):
                    if mode == "zeroshot":
                        print(f"[skip] {variant} seed {seed}: {path}.zip not found")
                    continue
                model = PPO.load(path)
                policy = lambda obs, m=model: m.predict(obs, deterministic=True)[0]
                result = evaluate_policy(policy, soils, weather, VARIANTS[variant], L)
                scores[variant].append(result)
                log(f"{mode}, {LABELS[variant]}, seed {seed} | "
                    + " | ".join(f"{site} {r['reward']:6.2f}" for site, r in result.items()))
        if any(scores.values()):
            print_agent_table(mode, scores, list(weather))


def cmd_baselines(args):
    L = CropParams().season_length
    soils, weather = build_test_data(L, args.n_soils)
    for name, policy in BASELINES.items():
        print_baseline_table(name, evaluate_policy(policy, soils, weather, VARIANTS["informed"], L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train on AquaCrop (finetune or scratch); no evaluation")
    t.add_argument("--variant", choices=list(VARIANTS), required=True)
    t.add_argument("--mode", choices=["finetune", "scratch"], required=True)
    t.add_argument("--steps", type=int, default=100_000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--yield_weight", type=float, default=0.0, help="try e.g. 1.0 during fine-tuning")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="evaluate saved checkpoints on the AquaCrop test set; no training")
    e.add_argument("--variant", choices=list(VARIANTS), default=None)
    e.add_argument("--seeds", default=None, help="comma-separated, e.g. 0,1,2 (default: 0-9)")
    e.add_argument("--n_soils", type=int, default=20, help="use fewer test soils for a quick test")
    e.set_defaults(func=cmd_eval)

    b = sub.add_parser("baselines", help="evaluate rule-based baselines on the AquaCrop test set")
    b.add_argument("--n_soils", type=int, default=20)
    b.set_defaults(func=cmd_baselines)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
