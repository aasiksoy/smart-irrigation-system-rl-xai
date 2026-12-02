import numpy as np
import gymnasium as gym
from gymnasium import spaces
from simulator.fao56 import SoilParams, CropParams, step_day, theta_from_w
from typing import Optional

class IrrigationEnv(gym.Env):

    IRRIGATION_LEVELS = [0.0, 5.0, 10.0, 15.0, 20.0]
    OBS_SCALE = np.array([0.5, 10.0, 50.0, 50.0, 1.0], dtype=np.float32)
    ROOT_DEPTH_MM = 600.0   # known root depth (0.6 m), to turn a theta change into mm

    def __init__(self, soil_options: list[SoilParams], weather_options,
                 crop: CropParams = None, informed: bool = False, remember_start: bool = False,
                 observe_et0: bool = True, forecast: str = "perfect", stress_memory: bool = False,
                 start_range=None, sensor_noise: float = 0.0, stress_window_mm: float = 0.0,
                 stress_margin: float = 0.02):
        """
        soil_options: list of SoilParams; one is picked at random each episode
        weather_options: list of seasons, each a list of (rain_mm, et0_mm) per day
        crop: crop curve; maize defaults if not given
        informed: if True, the agent also sees the true soil parameters
        remember_start: if True, the agent also sees the soil moisture of day 0
        observe_et0: if False, the ET0 input is always 0 (ablation)
        forecast: rain forecast for tomorrow: "perfect", "noisy" or "none"
        stress_memory: if True, the agent also sees whether stress has been detected yet and
            the soil moisture on the day it was first detected (see _detect_stress)
        start_range: None = every season starts at field capacity; (low, high) = the season
            starts at a random fraction in [low, high] of the plant-available water
        sensor_noise: standard deviation of the random error on each soil-moisture reading
            (0 = perfect sensor). The agent, A and B all use the noisy reading; the true soil
            water in the simulator stays exact.
        stress_window_mm: 0 = B judges each dry day on its own (the original detector).
            > 0 = B judges the last dry days together, until an unstressed crop would have
            used at least this many mm; this averages out sensor noise (see _detect_stress)
        stress_margin: how much less than normal the crop must use to count as stressed
            (0.02 = 2%, the original value)
        """
        super().__init__()
        self.soil_options = soil_options
        self.soil = None
        self.weather_options = weather_options
        self.weather = None
        self.crop = crop if crop is not None else CropParams()
        self.informed = informed
        self.remember_start = remember_start
        self.theta_start = 0.0
        if forecast not in ("perfect", "noisy", "none"):
            raise ValueError(f"unknown forecast type: {forecast}")
        self.observe_et0 = observe_et0
        self.forecast = forecast
        self.rain_forecast = None
        self.stress_memory = stress_memory
        self.start_range = start_range
        self.stress_seen = 0.0
        self.theta_stress = 0.0
        self.stress_day = -1
        self.sensor_noise = sensor_noise
        self.stress_window_mm = stress_window_mm
        self.stress_margin = stress_margin
        self.theta_read = 0.0
        self.dry_days = []
        self.detect_true_ks = 1.0

        self.action_space = spaces.Discrete(len(self.IRRIGATION_LEVELS))

        #what the agents see
        low = np.zeros(5, dtype=np.float32)
        high = np.array([1.0, 15.0, 200.0, 200.0, 1.0], dtype=np.float32) / self.OBS_SCALE

        if self.remember_start:
            low = np.concatenate([low, np.zeros(1, dtype=np.float32)])
            high = np.concatenate([high, np.ones(1, dtype=np.float32)])

        if self.stress_memory:
            low = np.concatenate([low, np.zeros(2, dtype=np.float32)])
            high = np.concatenate([high, np.ones(2, dtype=np.float32)])

        if self.informed:
            low = np.concatenate([low, np.zeros(3, dtype=np.float32)])
            high = np.concatenate([high, np.ones(3, dtype=np.float32)])

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)


    def _read_sensor(self):
        """The soil-moisture reading: the true value plus random sensor noise."""
        theta = theta_from_w(self.w, self.soil)
        if self.sensor_noise > 0.0:
            theta = float(np.clip(theta + self.np_random.normal(0.0, self.sensor_noise), 0.0, 1.0))
        return theta

    def _get_obs(self):

        theta = self.theta_read
        rain_today, et0 = self.weather[self.day]

        if len(self.weather) == self.day + 1 :
            rain_tomorrow = 0.0
        else:
            rain_tomorrow, _ = self.weather[self.day + 1]

        if self.forecast == "none":
            rain_tomorrow = 0.0
        elif self.forecast == "noisy":
            rain_tomorrow = self.rain_forecast[self.day]

        if not self.observe_et0:
            et0 = 0.0

        season_length = self.crop.season_length
        season_progress = self.day / season_length

        obs = np.array([theta, et0, rain_today, rain_tomorrow, season_progress],
                       dtype=np.float32) / self.OBS_SCALE

        if self.remember_start:
            obs = np.concatenate([obs, np.array([min(self.theta_start / 0.5, 1.0)], dtype=np.float32)])

        if self.stress_memory:
            memory = np.array([self.stress_seen, min(self.theta_stress / 0.5, 1.0)], dtype=np.float32)
            obs = np.concatenate([obs, memory])

        if self.informed:
            soil_info = np.array([self.soil.theta_wp / 0.5,
                                  self.soil.theta_fc / 0.5,
                                  self.soil.drain_rate], dtype=np.float32)
            obs = np.concatenate([obs, soil_info])

        return obs

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):

        super().reset(seed=seed)
        index = self.np_random.integers(0, len(self.weather_options))
        self.weather = self.weather_options[index]
        self.soil = self.soil_options[self.np_random.integers(0,len(self.soil_options))]
        if self.start_range is None:
            self.w = self.soil.w_fc
        else:
            fraction = self.np_random.uniform(self.start_range[0], self.start_range[1])
            self.w = self.soil.w_wp + fraction * (self.soil.w_fc - self.soil.w_wp)
        self.theta_read = self._read_sensor()
        self.theta_start = self.theta_read
        if self.forecast == "noisy":
            self.rain_forecast = self._make_noisy_forecast()
        self.stress_seen = 0.0
        self.theta_stress = 0.0
        self.stress_day = -1
        self.dry_days = []
        self.detect_true_ks = 1.0
        self.day = 0
        observation = self._get_obs()
        info = self._get_info()
        return observation, info


    def _make_noisy_forecast(self, p_miss=0.2, p_false=0.1, false_mean=3.0, error=0.4):
        """An imperfect forecast of tomorrow's rain for every day of the season.

        A rainy day is missed with probability p_miss, otherwise its amount is off by a
        random factor (log-normal, spread `error`). A dry day gets a false alarm with
        probability p_false. Made once per season in reset, so it stays the same within
        the season.
        """
        forecast = np.zeros(len(self.weather), dtype=np.float32)
        for day in range(len(self.weather) - 1):
            true_rain = self.weather[day + 1][0]
            if true_rain > 0.5:
                if self.np_random.random() >= p_miss:
                    forecast[day] = true_rain * np.exp(self.np_random.normal(0.0, error))
            elif self.np_random.random() < p_false:
                forecast[day] = self.np_random.exponential(false_mean)
        return np.minimum(forecast, 200.0)

    def _detect_stress(self, theta_before, theta_after, rain, irrigation, et0, true_ks=1.0):
        """Detect crop stress from the soil-moisture sensor alone.

        On a day without rain or irrigation, with the soil below field capacity (so nothing
        drains), the drop in soil moisture is exactly the water the crop used. If the crop
        used clearly less than an unstressed crop would (Kc x ET0), it is stressed. The
        moisture at the start of that day is remembered: it is just below the stress
        threshold. Uses only what a farmer knows: sensor readings, rain, own irrigation,
        ET0, the crop curve, the root depth and the day-0 reading (field capacity).

        With stress_window_mm > 0, the recent dry days are judged together: going back from
        today, take the shortest run of dry days in which an unstressed crop would have used
        at least stress_window_mm. The sensor noise then only enters through the first and
        last reading of that run, which is small compared with many days of water use. Rain
        or irrigation ends the run. The reading at the end of the run is remembered.
        true_ks is only stored to count false alarms afterwards; the agent never sees it.
        """
        if rain > 0.0 or irrigation > 0.0 or theta_before > self.theta_start:
            self.dry_days = []
            return
        potential = self.crop.kc(self.day) * et0

        if self.stress_window_mm <= 0.0:
            if potential < 0.1:
                return
            used = (theta_before - theta_after) * self.ROOT_DEPTH_MM
            if used < (1.0 - self.stress_margin) * potential:
                self.stress_seen = 1.0
                self.theta_stress = theta_before
                self.stress_day = self.day
                self.detect_true_ks = true_ks
            return

        self.dry_days.append((theta_before, theta_after, potential, true_ks))
        expected = 0.0
        for k in range(len(self.dry_days) - 1, -1, -1):
            expected += self.dry_days[k][2]
            if expected >= self.stress_window_mm:
                used = (self.dry_days[k][0] - theta_after) * self.ROOT_DEPTH_MM
                if used < (1.0 - self.stress_margin) * expected:
                    self.stress_seen = 1.0
                    self.theta_stress = theta_after
                    self.stress_day = self.day
                    self.detect_true_ks = true_ks
                return

    def _get_info(self):
        """Extra information for debugging and plots, not seen by the agent."""
        return {
            "day": self.day,
            "water_mm": self.w,
            "theta_wp": self.soil.theta_wp,
            "theta_fc": self.soil.theta_fc,
            "theta_sat": self.soil.theta_sat,
            "drain_rate": self.soil.drain_rate,
            "stress_seen": self.stress_seen,
        }

    def _compute_reward(self, irrigation, day_log):
        """ All terms are penalties, so the best day scores 0."""
        water_cost = irrigation * 0.02
        stress_cost = 2.0 * (1 - day_log["ks"])
        drainage_cost = day_log["drainage"] * 0.02
        return -(water_cost + stress_cost + drainage_cost)

    def step(self, action):
        irrigation = self.IRRIGATION_LEVELS[action]
        rain_today, et0 = self.weather[self.day]
        theta_before = self.theta_read
        self.w, day_log = step_day(self.w, rain_today, irrigation, et0, self.day, self.soil, self.crop)
        self.theta_read = self._read_sensor()

        if self.stress_memory and self.stress_seen == 0.0:
            self._detect_stress(theta_before, self.theta_read,
                                rain_today, irrigation, et0, day_log["ks"])

        reward = self._compute_reward(irrigation, day_log)

        self.day += 1
        
        terminated = True if self.day >= self.crop.season_length else False
        truncated = False

        if terminated:
            observation = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            observation = self._get_obs()

        info = self._get_info()
        info.update(day_log)

        return observation, reward, terminated, truncated, info