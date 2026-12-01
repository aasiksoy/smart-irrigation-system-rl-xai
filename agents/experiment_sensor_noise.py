"""Pipeline with a noisy soil-moisture sensor (synthetic weather, full start, 5 seeds).

Every agent is trained and tested with the same sensor noise. Two versions of B:
  single day : the original detector (judges each dry day on its own)
  window     : judges several dry days together, which averages out the noise
Noise 0 loads the existing pipeline models where they exist.

Run from the repo root:  python -m agents.experiment_sensor_noise
"""
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from simulator.irrigation_env import IrrigationEnv
from simulator.soils import make_soils
from tests.test_fao56 import synthetic_weather

SEEDS = [0, 1, 2, 3, 4]
TIMESTEPS = 300_000
T_95 = 2.776   # 95% confidence interval with 5 seeds
NOISE_LEVELS = [0.002]
WINDOW = {"stress_window_mm": 30.0, "stress_margin": 0.45}

AGENTS = {
    "blind": {},
    "informed": {"informed": True},
    "A": {"remember_start": True},
    "A + B (single day)": {"remember_start": True, "stress_memory": True},
}
FILE_NAMES = {"blind": "blind", "informed": "informed", "A": "start",
              "A + B (single day)": "start_and_stress", "A + B (window)": "start_and_stress_window"}

# noise 0: the models from the earlier runs (same setup), so they are loaded, not retrained
EXISTING = {
    "blind": "checkpoints/soil_experiment/ppo_mlp_many_soils_300k_seed{seed}",
    "informed": "checkpoints/soil_experiment/ppo_mlp_informed_300k_seed{seed}",
    "A": "checkpoints/soil_experiment/ppo_mlp_remember_start_300k_seed{seed}",
    "A + B (single day)": "checkpoints/pipeline/ppo_mlp_start_and_stress_300k_seed{seed}",
}

START = time.time()


def log(msg):
    print(f"[{(time.time() - START) / 60:.1f} min] {msg}", flush=True)


def model_path(name, noise, seed):
    if noise == 0.0 and name in EXISTING:
        return EXISTING[name].format(seed=seed)
    return f"checkpoints/sensor_noise/ppo_mlp_{FILE_NAMES[name]}_noise{noise}_300k_seed{seed}"


def get_model(path, flags, seed, train_soils, train_seasons):
    if os.path.exists(path + ".zip"):
        return PPO.load(path), "loaded"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model = PPO("MlpPolicy", IrrigationEnv(train_soils, train_seasons, **flags), verbose=0, seed=seed)
    model.learn(total_timesteps=TIMESTEPS)
    model.save(path)
    return model, "trained"


def evaluate(model, flags, soils, seasons):
    rewards, irrigation, stressed, detected, false_alarms, errors = [], [], [], [], [], []
    episode = 0
    for soil in soils:
        for season in seasons:
            env = IrrigationEnv([soil], [season], **flags)
            obs, info = env.reset(seed=episode)
            episode += 1
            total, water, days, done = 0.0, 0.0, 0, False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(int(action))
                total += reward
                water += info["irrigation"]
                days += info["ks"] < 1.0
                done = terminated or truncated
            rewards.append(total)
            irrigation.append(water)
            stressed.append(days)
            detected.append(env.stress_seen)
            if env.stress_seen:
                false_alarms.append(env.detect_true_ks >= 1.0)
                errors.append(env.theta_stress - soil.w_stress / (1000 * soil.root_depth_m))
    return {"reward": np.mean(rewards), "irrigation": np.mean(irrigation),
            "stressed": np.mean(stressed), "detected": np.mean(detected),
            "false_alarms": np.mean(false_alarms) if false_alarms else 0.0,
            "error": np.mean(errors) if errors else float("nan")}


def print_table(noise, scores):
    blind = np.mean([s["reward"] for s in scores["blind"]])
    informed = np.mean([s["reward"] for s in scores["informed"]])
    print(f"\nSensor noise {noise}: 20 unseen test soils x 10 test seasons, mean +- std over {len(SEEDS)} seeds")
    print(f"{'agent':20s} | {'reward':>14s} | {'95% CI':>16s} | gap closed | irrigation | stressed "
          f"| B: detected, false alarms, theta error")
    for name, group in scores.items():
        if not group:
            continue
        r = np.array([s["reward"] for s in group])
        half = T_95 * r.std(ddof=1) / np.sqrt(len(r))
        line = (f"{name:20s} | {r.mean():6.2f} +- {r.std():4.2f} | [{r.mean() - half:6.2f}, {r.mean() + half:6.2f}] "
                f"| {100 * (r.mean() - blind) / (informed - blind):9.0f}% "
                f"| {np.mean([s['irrigation'] for s in group]):7.0f} mm "
                f"| {np.mean([s['stressed'] for s in group]):8.1f}")
        if AGENTS[name].get("stress_memory"):
            line += (f" | {100 * np.mean([s['detected'] for s in group]):3.0f}%, "
                     f"{100 * np.mean([s['false_alarms'] for s in group]):3.0f}%, "
                     f"{np.nanmean([s['error'] for s in group]):+.3f}")
        print(line)


def main():
    train_soils = make_soils(50, seed=0)
    test_soils = make_soils(20, seed=1000)
    train_seasons = [synthetic_weather(125, i) for i in range(0, 100)]
    test_seasons = [synthetic_weather(125, i) for i in range(100, 110)]

    for noise in NOISE_LEVELS:
        for flags in AGENTS.values():
            check_env(IrrigationEnv(train_soils, train_seasons, sensor_noise=noise, **flags))
    log("check_env passed")

    all_scores = {}
    for noise in NOISE_LEVELS:
        scores = {name: [] for name in AGENTS}
        for seed in SEEDS:
            for name, agent_flags in AGENTS.items():
                flags = {**agent_flags, "sensor_noise": noise}
                model, status = get_model(model_path(name, noise, seed), flags, seed,
                                          train_soils, train_seasons)
                result = evaluate(model, flags, test_soils, test_seasons)
                scores[name].append(result)
                log(f"noise {noise}, {name}, seed {seed} ({status}) | reward {result['reward']:6.2f} "
                    f"| irrigation {result['irrigation']:4.0f} mm | stressed {result['stressed']:4.1f}")
        all_scores[noise] = scores
        print_table(noise, scores)

    print("\n\nSUMMARY")
    for noise, scores in all_scores.items():
        print_table(noise, scores)


if __name__ == "__main__":
    main()