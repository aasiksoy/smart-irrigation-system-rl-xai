"""Can a short retraining with the real sensor setup fix the point-sensor drop?

Train: the real-weather FAO-56 models (blind, informed, A; 10 seeds) are fine-tuned for 100k steps
in AquaCrop WITH a point sensor at 20-30 cm (same settings as the earlier AquaCrop fine-tuning:
training soils seed 0, train years 1990-2015, learning rate 1e-4). Finished models are skipped,
so the script can be restarted after a job ends.

Eval: on the same 10 test soils x 8 test years per site as eval_point_sensor.py, compares
  - zero-shot, point sensor 20-30 cm      (read from results/point_sensor/point_sensor.csv)
  - fine-tuned WITH the point sensor      (new)
  - fine-tuned with the root-zone average (reference: the earlier fine-tuned models)

Run from the repo root:
  python -m agents.point_sensor.finetune_point_sensor train                 # ~2 h
  python -m agents.point_sensor.finetune_point_sensor eval | tee results/point_sensor/finetune_point_sensor.txt   # ~35 min
  python -m agents.point_sensor.finetune_point_sensor train --seeds 0 --steps 5000   # quick test
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from simulator.fao56 import CropParams
from agents.transfer_aquacrop import FAO_CKPT, AQUA_CKPT, VARIANTS, build_train_data, build_test_data
from agents.point_sensor.point_sensor_env import PointSensorAquacropEnv
from agents.point_sensor.eval_point_sensor import AGENTS, N_SOILS, ci, evaluate

DEPTH = (0.2, 0.3)
POINT_CKPT = "checkpoints/aquacrop_point2030/ppo_{variant}_finetune_seed{seed}"
ZERO_SHOT_CSV = "results/point_sensor/point_sensor.csv"
OUT = "results/point_sensor"

START = time.time()


def log(msg):
    print(f"[{(time.time() - START) / 60:.1f} min] {msg}", flush=True)


def cmd_train(args):
    L = CropParams().season_length
    soils, weather = build_train_data(L)
    for seed in args.seeds:
        for variant, label in AGENTS.items():
            out = POINT_CKPT.format(variant=variant, seed=seed)
            if args.steps != 100_000:          # quick tests never overwrite or block the real models
                out += f"_test{args.steps}"
            if os.path.exists(out + ".zip"):
                log(f"{label}, seed {seed}: already trained, skipped")
                continue
            env = Monitor(PointSensorAquacropEnv(soils, weather, season_length=L, sensor_depth=DEPTH,
                                                 **VARIANTS[variant]))
            model = PPO.load(FAO_CKPT.format(variant=variant, seed=seed), env=env, seed=seed,
                             custom_objects={"observation_space": env.observation_space,
                                             "action_space": env.action_space,
                                             "learning_rate": 1e-4})
            model.learn(total_timesteps=args.steps)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            model.save(out)
            env.close()
            log(f"{label}, seed {seed}: fine-tuned with point sensor, saved {out}")


def cmd_eval(args):
    L = CropParams().season_length
    soils, weather = build_test_data(L, N_SOILS)
    rows = []
    conditions = {
        "fine-tuned with point sensor": (POINT_CKPT, DEPTH),
        "fine-tuned with root-zone average (reference)": (AQUA_CKPT.replace("{mode}", "finetune"), None),
    }
    for seed in args.seeds:
        for variant, label in AGENTS.items():
            for condition, (template, depth) in conditions.items():
                path = template.format(variant=variant, seed=seed)
                if not os.path.exists(path + ".zip"):
                    print(f"[skip] {condition}, {label}, seed {seed}: {path}.zip not found")
                    continue
                for site, r in evaluate(PPO.load(path), variant, depth, soils, weather, L).items():
                    rows.append({"agent": label, "seed": seed, "condition": condition, "site": site, **r})
            log(f"{label}, seed {seed} done")
    df = pd.DataFrame(rows)

    zero = pd.read_csv(ZERO_SHOT_CSV)
    zero = zero[(zero.sensor == "point sensor 20-30 cm") & zero.seed.isin(args.seeds)]
    zero = zero.drop(columns="sensor").assign(condition="zero-shot, point sensor")
    df = pd.concat([zero, df], ignore_index=True)
    df.to_csv(f"{OUT}/finetune_point_sensor.csv", index=False)

    order = ["zero-shot, point sensor", "fine-tuned with point sensor",
             "fine-tuned with root-zone average (reference)"]
    print(f"\n=== Point sensor 20-30 cm: zero-shot vs. fine-tuned with that sensor ({len(args.seeds)} seeds, "
          f"{N_SOILS} unseen soils x 8 test years per site) ===")
    for site in weather:
        print(f"\n{site}")
        print(f"{'condition':46s} | {'blind':>15s} | {'informed':>15s} | {'A':>15s} | A stressed d | A irrigation")
        for condition in order:
            g = df[(df.site == site) & (df.condition == condition)]
            if g.empty:
                continue
            cells = [f"{g[g.agent == a].reward.mean():7.2f} ± {g[g.agent == a].reward.std():4.2f}"
                     for a in AGENTS.values()]
            a = g[g.agent == "A"]
            print(f"{condition:46s} | " + " | ".join(f"{c:>15s}" for c in cells)
                  + f" | {a.stressed.mean():12.1f} | {a.irrigation.mean():9.0f} mm")

    print("\nA: reward gained by fine-tuning with the point sensor (vs. zero-shot with it), and the remaining "
          "difference to the reference (fine-tuned with root-zone average); mean [95% CI]")
    key = ["agent", "seed", "site"]
    zs = df[df.condition == order[0]].set_index(key).reward
    fp = df[df.condition == order[1]].set_index(key).reward
    ref = df[df.condition == order[2]].set_index(key).reward
    for site in weather:
        gain = (fp - zs).xs("A", level="agent").xs(site, level="site").dropna()
        left = (fp - ref).xs("A", level="agent").xs(site, level="site").dropna()
        print(f"{site:8s}: gain {gain.mean():+6.2f} [±{ci(gain):4.2f}] (better in {int((gain > 0).sum())}/{len(gain)} seeds)"
              f" | vs reference {left.mean():+6.2f} [±{ci(left):4.2f}]")
    log(f"done; files in {OUT}/")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=list(range(10)))
    t.add_argument("--steps", type=int, default=100_000)
    t.set_defaults(func=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=list(range(10)))
    e.set_defaults(func=cmd_eval)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
