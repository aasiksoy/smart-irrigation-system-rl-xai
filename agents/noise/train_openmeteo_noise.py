"""Real-weather pipeline (blind, informed, A, A + B) with a NOISY moisture sensor.

Same setup as `python -m agents.experiment_pipeline openmeteo` (10 seeds, 300k steps, 50 training
soils, 20 unseen test soils, train 1990-2015 / test 2016-2023), but every agent is trained and
tested with sensor noise SENSOR_NOISE (default 0.002 m3/m3: a good sensor, readings averaged over
the day). Models go to their own folder, so the perfect-sensor models are never touched.
Finished models are loaded, not retrained, so the script can be restarted after a job ends.

Run from the repo root:  SENSOR_NOISE=0.002 python -m agents.noise.train_openmeteo_noise
"""
import os

from stable_baselines3.common.env_checker import check_env

import agents.experiment_pipeline as pipeline
from simulator.fao56 import CropParams
from simulator.irrigation_env import IrrigationEnv
from simulator.soils import make_soils
from simulator.weather import load_seasons

SENSOR_NOISE = float(os.environ.get("SENSOR_NOISE", "0.002"))
TAG = "_noise" + f"{SENSOR_NOISE:g}".replace(".", "")
SEEDS = list(range(10))

pipeline.SEEDS = SEEDS        # print_table uses the module's seed count and t-value
pipeline.T_95 = 2.262         # 95% CI with 10 seeds


def main():
    train_soils = make_soils(50, seed=0)
    test_soils = make_soils(20, seed=1000)
    length = CropParams().season_length
    train_seasons = [season for site, start in pipeline.PLANTING.items()
                     for season in load_seasons(site, pipeline.TRAIN_YEARS, start, length)]
    test_sets = {site: load_seasons(site, pipeline.TEST_YEARS, start, length)
                 for site, start in pipeline.PLANTING.items()}
    paths = {name: path.replace("checkpoints/pipeline_openmeteo/", f"checkpoints/pipeline_openmeteo{TAG}/")
             for name, path in pipeline.OPENMETEO_PATHS.items()}
    agents = {name: {**flags, "sensor_noise": SENSOR_NOISE} for name, flags in pipeline.AGENTS.items()}
    pipeline.log(f"real weather, sensor noise {SENSOR_NOISE}: {len(train_seasons)} training seasons; "
                 f"models in checkpoints/pipeline_openmeteo{TAG}/")

    for flags in agents.values():
        check_env(IrrigationEnv(train_soils, train_seasons, **flags))
    pipeline.log("check_env passed")

    scores = {site: {name: [] for name in agents} for site in test_sets}
    for seed in SEEDS:
        for name, flags in agents.items():
            model, status = pipeline.get_model(paths[name].format(seed=seed), flags, seed,
                                               train_soils, train_seasons)

            def choose_action(obs, env, model=model):
                return model.predict(obs, deterministic=True)[0]

            for site, seasons in test_sets.items():
                result = pipeline.evaluate(choose_action, flags, test_soils, seasons)
                scores[site][name].append(result)
                pipeline.log(f"{name}, seed {seed} ({status}), {site} | irrigation {result['irrigation']:4.0f} mm "
                             f"| stressed days {result['stressed_days']:4.1f} | reward {result['reward']:7.2f}")

    for site, seasons in test_sets.items():
        threshold = pipeline.evaluate(pipeline.threshold_rule, {}, test_soils, seasons)
        pipeline.print_table(f"{site}, sensor noise {SENSOR_NOISE}: 20 unseen test soils x "
                             f"{len(seasons)} test seasons", scores[site], threshold)


if __name__ == "__main__":
    main()
