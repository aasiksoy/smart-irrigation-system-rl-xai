"""Do sensors at several depths (a profile probe, as used in practice) avoid the single-sensor drop?

The real-weather FAO-56 models (perfect sensor, 10 seeds) are run unchanged in AquaCrop - no
retraining - with the AVERAGE of 2 or 3 point sensors:
  2 sensors at 15 and 45 cm        (layers 10-20 and 40-50 cm)
  3 sensors at 15, 35 and 55 cm    (layers 10-20, 30-40 and 50-60 cm)
and compared with the results already in results/point_sensor/point_sensor.csv for the root-zone
average they were trained with and for one sensor at 20-30 cm. Same soils, seasons and seeds.

Run from the repo root (~35 min):
  python -m agents.point_sensor.eval_multi_sensor | tee results/point_sensor/multi_sensor.txt
  python -m agents.point_sensor.eval_multi_sensor 0     # quick test, 1 seed
"""
import os
import sys
import time

import pandas as pd
from stable_baselines3 import PPO

from simulator.fao56 import CropParams
from agents.transfer_aquacrop import FAO_CKPT, build_test_data
from agents.point_sensor.eval_point_sensor import AGENTS, N_SOILS, ci, evaluate

SEEDS = list(range(10))
SENSORS = {
    "2 sensors (15, 45 cm)": [(0.1, 0.2), (0.4, 0.5)],
    "3 sensors (15, 35, 55 cm)": [(0.1, 0.2), (0.3, 0.4), (0.5, 0.6)],
}
SINGLE_CSV = "results/point_sensor/point_sensor.csv"
OUT = "results/point_sensor"
REFERENCE = "root-zone average (as trained)"
ORDER = [REFERENCE, "point sensor 20-30 cm", *SENSORS]

START = time.time()


def log(msg):
    print(f"[{(time.time() - START) / 60:.1f} min] {msg}", flush=True)


def main():
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else SEEDS
    L = CropParams().season_length
    soils, weather = build_test_data(L, N_SOILS)

    rows = []
    for seed in seeds:
        for variant, label in AGENTS.items():
            model = PPO.load(FAO_CKPT.format(variant=variant, seed=seed))
            for sensor, depths in SENSORS.items():
                for site, r in evaluate(model, variant, depths, soils, weather, L).items():
                    rows.append({"agent": label, "seed": seed, "sensor": sensor, "site": site, **r})
            log(f"{label}, seed {seed} done")
    new = pd.DataFrame(rows)
    old = pd.read_csv(SINGLE_CSV)
    old = old[old.seed.isin(seeds) & old.sensor.isin([REFERENCE, "point sensor 20-30 cm"])]
    df = pd.concat([old, new], ignore_index=True)
    df.to_csv(f"{OUT}/multi_sensor.csv", index=False)

    print(f"\n=== AquaCrop zero-shot (no retraining): one vs. several sensor depths ({len(seeds)} seeds, "
          f"{N_SOILS} unseen soils x 8 test years per site) ===")
    for site in weather:
        print(f"\n{site}")
        print(f"{'sensor':32s} | {'blind':>15s} | {'informed':>15s} | {'A':>15s} | A stressed d | A irrigation")
        for sensor in ORDER:
            g = df[(df.site == site) & (df.sensor == sensor)]
            cells = [f"{g[g.agent == a].reward.mean():7.2f} ± {g[g.agent == a].reward.std():4.2f}"
                     for a in AGENTS.values()]
            a = g[g.agent == "A"]
            print(f"{sensor:32s} | " + " | ".join(f"{c:>15s}" for c in cells)
                  + f" | {a.stressed.mean():12.1f} | {a.irrigation.mean():9.0f} mm")

    print(f"\nA's reward change vs. the root-zone average it was trained with (mean [95% CI], seeds worse); "
          f"negative = worse")
    ref = df[df.sensor == REFERENCE].set_index(["agent", "seed", "site"]).reward
    for sensor in ORDER[1:]:
        cur = df[df.sensor == sensor].set_index(["agent", "seed", "site"]).reward
        change = (cur - ref).reset_index()
        for site in weather:
            c = change[(change.agent == "A") & (change.site == site)].reward.dropna()
            print(f"{sensor:28s} {site:8s}: {c.mean():+6.2f} [±{ci(c):4.2f}]  worse in {int((c < 0).sum())}/{len(c)} seeds")
    log(f"done; files in {OUT}/")


if __name__ == "__main__":
    main()
