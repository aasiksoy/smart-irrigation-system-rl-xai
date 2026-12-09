"""Does the agent still work when the sensor measures ONE depth instead of the root-zone average?

The real-weather FAO-56 models (perfect sensor, 10 seeds) are run unchanged in AquaCrop with
three sensors: the root-zone average they were trained with (reference), a point sensor at
20-30 cm, and a point sensor at 40-50 cm. Same test soils, same seasons, same seeds, so the
comparison is paired. No training.

Run from the repo root (~50 min with the defaults):
  python -m agents.point_sensor.eval_point_sensor | tee results/point_sensor/point_sensor.txt
  python -m agents.point_sensor.eval_point_sensor 0      # quick test, 1 seed (~5 min)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from simulator.fao56 import CropParams
from agents.transfer_aquacrop import FAO_CKPT, VARIANTS, build_test_data, run_episode
from agents.point_sensor.point_sensor_env import PointSensorAquacropEnv

SEEDS = list(range(10))
N_SOILS = 10
SENSORS = {
    "root-zone average (as trained)": None,
    "point sensor 20-30 cm": (0.2, 0.3),
    "point sensor 40-50 cm": (0.4, 0.5),
}
AGENTS = {"blind": "blind", "informed": "informed", "start": "A"}
T_95 = {1: float("nan"), 2: 12.706, 3: 4.303, 5: 2.776, 10: 2.262}
OUT = "results/point_sensor"

START = time.time()


def log(msg):
    print(f"[{(time.time() - START) / 60:.1f} min] {msg}", flush=True)


def evaluate(model, variant, sensor_depth, soils, weather_by_site, L):
    policy = lambda obs: model.predict(obs, deterministic=True)[0]
    results = {}
    for site, seasons in weather_by_site.items():
        rows, episode = [], 0
        for season in seasons:
            for soil in soils:
                env = PointSensorAquacropEnv([soil], [season], season_length=L,
                                             sensor_depth=sensor_depth, **VARIANTS[variant])
                rows.append(run_episode(policy, env, seed=episode))
                episode += 1
                env.close()
        results[site] = {k: float(np.mean([r[k] for r in rows]))
                         for k in ["reward", "irrigation", "stressed", "yield"]}
    return results


def ci(values):
    v = np.asarray(values, dtype=float)
    return T_95.get(len(v), 2.262) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")


def main():
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else SEEDS
    os.makedirs(OUT, exist_ok=True)
    L = CropParams().season_length
    soils, weather = build_test_data(L, N_SOILS)
    log(f"{len(soils)} test soils, " + ", ".join(f"{s} {len(w)} seasons" for s, w in weather.items()))

    rows = []
    for seed in seeds:
        for variant, label in AGENTS.items():
            model = PPO.load(FAO_CKPT.format(variant=variant, seed=seed))
            for sensor, depth in SENSORS.items():
                for site, r in evaluate(model, variant, depth, soils, weather, L).items():
                    rows.append({"agent": label, "seed": seed, "sensor": sensor, "site": site, **r})
            log(f"{label}, seed {seed} done")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/point_sensor.csv", index=False)

    print(f"\n=== AquaCrop zero-shot with a sensor at one depth ({len(seeds)} seeds, {N_SOILS} unseen soils "
          f"x 8 test years per site) ===")
    for site in weather:
        print(f"\n{site}")
        print(f"{'sensor':32s} | {'blind':>15s} | {'informed':>15s} | {'A':>15s} | A gap closed "
              f"| A stressed d | A irrigation")
        for sensor in SENSORS:
            g = df[(df.site == site) & (df.sensor == sensor)]
            means = {a: g[g.agent == a].reward for a in AGENTS.values()}
            gap = 100 * (means["A"].mean() - means["blind"].mean()) / (means["informed"].mean() - means["blind"].mean())
            cells = [f"{means[a].mean():7.2f} ± {means[a].std():4.2f}" for a in AGENTS.values()]
            a = g[g.agent == "A"]
            print(f"{sensor:32s} | " + " | ".join(f"{c:>15s}" for c in cells)
                  + f" | {gap:11.0f}% | {a.stressed.mean():12.1f} | {a.irrigation.mean():9.0f} mm")

    print("\nPaired change in A's reward vs. the root-zone average it was trained with "
          "(mean [95% CI], seeds that got worse); negative = worse")
    ref = df[df.sensor == "root-zone average (as trained)"].set_index(["agent", "seed", "site"]).reward
    for sensor in list(SENSORS)[1:]:
        cur = df[df.sensor == sensor].set_index(["agent", "seed", "site"]).reward
        change = (cur - ref).reset_index()
        for site in weather:
            c = change[(change.agent == "A") & (change.site == site)].reward
            print(f"{sensor:24s} {site:8s}: {c.mean():+6.2f} [±{ci(c):4.2f}]  worse in {int((c < 0).sum())}/{len(c)} seeds")
    log(f"done; files in {OUT}/")


if __name__ == "__main__":
    main()
