"""Transfer PPO agents (blind / informed) from the FAO-56 IrrigationEnv to AquaCrop.
Single file, two separate subcommands: `train` and `eval`.

Run from repo root:
  # train (finetune from FAO-56 checkpoint, or scratch on AquaCrop)
  python -m agents.transfer_aquacrop train --variant informed --mode finetune --steps 100000
  python -m agents.transfer_aquacrop train --variant blind    --mode scratch  --steps 100000

  # evaluate saved checkpoints (zero-shot uses the FAO-56 checkpoint directly, no training needed)
  python -m agents.transfer_aquacrop eval
  python -m agents.transfer_aquacrop eval --variant informed

  # rule-based reference points (zero irrigation, wet upper bound, agronomic threshold)
  python -m agents.transfer_aquacrop baselines

Modes
  zeroshot : FAO-56-trained checkpoint evaluated on AquaCrop untouched (eval only)
  finetune : FAO-56-trained checkpoint, keep training on AquaCrop (lower LR)
  scratch  : fresh PPO trained only on AquaCrop (reference for the transfer gain)
"""
import argparse
import os

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from simulator.fao56 import CropParams
from simulator.soils import make_soils
from simulator.aquacrop_irrigation_env import AquacropIrrigationEnv, soil_from_params, make_weather_df

SEED = 0
PLANTING = {"leuven": "05-01", "nicosia": "04-01", "seville": "04-15"}
TRAIN_YEARS = range(1990, 2016)
TEST_YEARS = range(2016, 2024)
TAIL_DAYS = 60  # AquaCrop ends at maturity/harvest, so give it weather beyond season_length

FAO_CKPT = "checkpoints/openmeteo_experiment/ppo_mlp_{variant}_seed{seed}"
AQUA_CKPT = "checkpoints/aquacrop_experiment/ppo_{variant}_{mode}_seed{seed}"


# Data adapters
def load_aquacrop_weather(site, years, start_mmdd, season_length):
    df = pd.read_csv(f"data/weather_{site}.csv", parse_dates=["date"]).set_index("date")
    out = []
    for y in years:
        s = pd.Timestamp(f"{y}-{start_mmdd}")
        w = df.loc[s : s + pd.Timedelta(days=season_length + TAIL_DAYS - 1)]
        if len(w) < season_length:
            continue
        out.append(make_weather_df(w["rain"], w["et0"], w["tmin"], w["tmax"], s))
    return out


def to_aquacrop_soils(soils):
    # AquaCrop handles p as a crop property rather than a soil property.
    # AquaCrop dynamically changes root_depth_m from a lower bound to crop's upper bound.
    return [soil_from_params(s.theta_wp, s.theta_fc, s.theta_sat, s.drain_rate) for s in soils]


def build_train_data(season_length):
    soils = to_aquacrop_soils(make_soils(50, seed=100))
    weather = [w for site, start in PLANTING.items()
               for w in load_aquacrop_weather(site, TRAIN_YEARS, start, season_length)]
    return soils, weather


def build_test_data(season_length):
    soils = to_aquacrop_soils(make_soils(20, seed=1000))   # same unseen soils as FAO-56 test
    weather = {site: load_aquacrop_weather(site, TEST_YEARS, start, season_length)
               for site, start in PLANTING.items()}
    return soils, weather


# Evaluation helpers
def run_episode(policy, env):
    """policy(obs) -> action. Returns per-episode metrics."""
    obs, _ = env.reset(seed=0)
    if hasattr(policy, "reset"):   # stateful baselines (e.g. fixed interval) restart each episode
        policy.reset()
    done, ret, stressed, drain, info = False, 0.0, 0, 0.0, {}
    while not done:
        obs, r, done, _, info = env.step(int(policy(obs)))
        ret += r
        stressed += info["ks"] < 1.0
        drain += info["drainage"]
    return (info["irrigation_total"], stressed, drain, info.get("dry_yield", 0.0), ret, env.day)


def evaluate_policy(policy, soils, weather_by_site, informed, season_length):
    """Returns {site: (irrigation, stressed_days, drainage, dry_yield, reward, end_day, n_episodes)}."""
    results = {}
    for site, seasons in weather_by_site.items():
        rows = []
        for w in seasons:
            for soil in soils:
                env = AquacropIrrigationEnv([soil], [w], season_length=season_length, informed=informed)
                rows.append(run_episode(policy, env))
                env.close()
        results[site] = (*np.mean(rows, axis=0), len(rows))
    return results


def print_table(name, results):
    print(f"\n=== {name} ===")
    print(f"{'site':8s} | {'irrig mm':>8s} | {'stress d':>8s} | {'drain mm':>8s} | "
          f"{'yield t/ha':>10s} | {'reward':>8s} | {'end day':>7s} | n")
    for site, (irr, stressed, dr, y, rew, day, n) in results.items():
        print(f"{site:8s} | {irr:8.0f} | {stressed:8.1f} | {dr:8.0f} | {y:10.2f} | {rew:8.1f} | {day:7.0f} | {n}")


# Baseline policies: policy(obs) -> action index. Use informed=True envs so obs holds wp/fc.
# Informed obs layout: [theta/0.5, et0/10, rain/50, rain_tmrw/50, progress, wp/0.5, fc/0.5, drain]
def zero_irrigation(obs):
    """Lower bound: never irrigate."""
    return 0


def daily_10mm(obs):
    """Wet upper bound: 10 mm every day (action 2). Wasteful but rarely water-stressed."""
    return 2


class FixedIntervalBaseline:
    """Timer baseline (same as baselines_openmeteo.py): `action` every `interval_days` days.
    Default: 5 mm (action 1) every 3 days."""
    def __init__(self, interval_days=3, action=1):
        self.interval_days = interval_days
        self.action = action
        self.day = 0

    def reset(self):
        self.day = 0

    def __call__(self, obs):
        self.day += 1
        return self.action if (self.day % self.interval_days == 0) else 0


def threshold_policy(obs, p=0.5, root_depth_mm=600.0, levels=AquacropIrrigationEnv.IRRIGATION_LEVELS):
    """Agronomic rule: when root-zone depletion exceeds p of (fc - wp), apply the dose
    closest to the deficit back to field capacity (capped by the available levels)."""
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
    "Threshold (p=0.5)": threshold_policy,
}


# Subcommands
def cmd_train(args):
    informed = args.variant == "informed"
    L = CropParams().season_length
    soils, weather = build_train_data(L)
    env = Monitor(AquacropIrrigationEnv(soils, weather, season_length=L,
                                        informed=informed, yield_weight=args.yield_weight))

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
    model.save(out)
    print(f"Saved {out}")
    env.close()


def cmd_eval(args):
    variants = [args.variant] if args.variant else ["blind", "informed"]
    L = CropParams().season_length
    soils, weather = build_test_data(L)

    for variant in variants:
        informed = variant == "informed"
        ckpts = {
            "zeroshot (FAO-56 ckpt)": FAO_CKPT.format(variant=variant, seed=args.seed),
            "finetune": AQUA_CKPT.format(variant=variant, mode="finetune", seed=args.seed),
            "scratch": AQUA_CKPT.format(variant=variant, mode="scratch", seed=args.seed),
        }
        for label, path in ckpts.items():
            if not os.path.exists(path + ".zip"):
                print(f"[skip] {variant} / {label}: {path}.zip not found")
                continue
            model = PPO.load(path)  # no env needed for predict
            policy = lambda obs, m=model: m.predict(obs, deterministic=True)[0]
            print_table(f"{variant} / {label}", evaluate_policy(policy, soils, weather, informed, L))


def cmd_baselines(args):
    L = CropParams().season_length
    soils, weather = build_test_data(L)
    for name, policy in BASELINES.items():
        print_table(f"baseline / {name}", evaluate_policy(policy, soils, weather, True, L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train on AquaCrop (finetune or scratch); no evaluation")
    t.add_argument("--variant", choices=["blind", "informed"], required=True)
    t.add_argument("--mode", choices=["finetune", "scratch"], required=True)
    t.add_argument("--steps", type=int, default=100_000)
    t.add_argument("--seed", type=int, default=SEED)
    t.add_argument("--yield_weight", type=float, default=0.0, help="try e.g. 1.0 during fine-tuning")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="evaluate saved checkpoints on the AquaCrop test set; no training")
    e.add_argument("--variant", choices=["blind", "informed"], default=None)
    e.add_argument("--seed", type=int, default=SEED)
    e.set_defaults(func=cmd_eval)

    b = sub.add_parser("baselines", help="evaluate rule-based baselines on the AquaCrop test set")
    b.set_defaults(func=cmd_baselines)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()