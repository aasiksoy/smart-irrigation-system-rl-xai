import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from aquacrop import AquaCropModel, Crop, InitialWaterContent, Soil, IrrigationManagement

from simulator.fao56 import CropParams


# AquaCrop requires a DataFrame with: ['MinTemp', 'MaxTemp', 'Precipitation', 'ReferenceET', 'Date']

# Helper Functions
def soil_from_params(theta_wp, theta_fc, theta_sat, drain_rate, dz=None):
    """AquaCrop soil built from the values of FAO-56 SoilParams.

    The profile is 0.6 m deep by default (6 layers of 0.1 m), the same as the FAO-56 root
    zone. Then the drainage AquaCrop reports (water leaving the bottom of the profile) is
    the water leaving the root zone, like the drainage in the FAO-56 reward.
    AquaCrop drainage characteristic: tau = 0.0866 * Ksat^0.35, in [0, 1].
    """
    if dz is None:
        dz = [0.1] * 6
    soil = Soil("custom", dz=dz)
    tau = float(np.clip(drain_rate, 0.01, 1.0))
    ksat = (tau / 0.0866) ** (1.0 / 0.35)
    soil.add_layer(sum(dz), theta_wp, theta_fc, theta_sat, ksat, 100)  # penetrability = 100
    return soil


def make_weather_df(rain, et0, tmin, tmax, start_date):
    # Temperatures are a requirement for AquaCrop (growing degree days).
    # Extra 'tail' days are added after season_length because the crop should reach maturity
    # (AquaCrop ends the episode at harvest, not on a fixed date).
    n = len(rain)
    return pd.DataFrame({
        "MinTemp": np.asarray(tmin, dtype=float),
        "MaxTemp": np.asarray(tmax, dtype=float),
        "Precipitation": np.asarray(rain, dtype=float),
        "ReferenceET": np.asarray(et0, dtype=float),
        "Date": pd.date_range(start_date, periods=n),
    })


# water_flux column indices (AquaCrop-OSPy per-day output array):
# deep percolation (drainage term in the reward), transpiration and potential transpiration
# (stress signal ks = Tr / TrPot)
_DEEP, _TR, _TRPOT = 9, 15, 16


class AquacropIrrigationEnv(gym.Env):
    """Same interface and observation layout as simulator.irrigation_env.IrrigationEnv, so
    agents trained on FAO-56 can be run here unchanged (zero-shot transfer).

    Observation: [theta, ET0, rain today, rain tomorrow, progress]
                 + [A] if remember_start
                 + [stress seen, B] if stress_memory
                 + [wp, fc, drain] if informed
    """
    IRRIGATION_LEVELS = [0.0, 5.0, 10.0, 15.0, 20.0]
    OBS_SCALE = np.array([0.5, 10.0, 50.0, 50.0, 1.0], dtype=np.float32)
    ROOT_DEPTH_M = 0.6                     # same fixed 0.6 m sensor depth as IrrigationEnv.ROOT_DEPTH_MM
    metadata = {"render_modes": ["human"]}

    def __init__(self, soil_options: list, weather_options: list, crop_name: str = "Maize",
                 season_length: int = 125, informed: bool = False, remember_start: bool = False,
                 stress_memory: bool = False, sensor_noise: float = 0.0, stress_margin: float = 0.02,
                 yield_weight: float = 0.0, crop_kwargs=None, render_mode=None):
        """
        soil_options: list of aquacrop Soil objects (see soil_from_params); one per episode
        weather_options: list of DataFrames from make_weather_df; one per episode.
            The first date is the planting date and the simulation start.
        season_length: SAME value as CropParams.season_length (used for season_progress only)
        informed: add [theta_wp, theta_fc, drain_rate] to the observation
        remember_start: add the sensor reading of day 0 (A = field capacity)
        stress_memory: add [stress seen yet, sensor reading when stress was first detected] (B).
            Detection uses only the sensor, rain, own irrigation, ET0 and the FAO-56 crop
            curve (what a farmer knows), exactly as in IrrigationEnv. It does NOT know
            AquaCrop's own crop model, so this is a real test of the detector.
        sensor_noise: standard deviation of the random error on each moisture reading
        stress_margin: how much less than normal the crop must use to count as stressed
        yield_weight: reward += yield_weight * dry yield (t/ha) at harvest. 0.0 keeps the
            reward identical in form to IrrigationEnv.
        """
        super().__init__()
        self.soil_options = soil_options
        self.weather_options = weather_options
        self.crop_name = crop_name
        # Align AquaCrop with fao56.py: fixed 0.6 m root zone (SoilParams.root_depth_m) and
        # stress onset at 50% depletion (SoilParams.p = 0.5 -> AquaCrop stomatal-closure p_up2).
        # Pass crop_kwargs={} to keep AquaCrop's own maize defaults (roots to 2.3 m, p_up2=0.69).
        self.crop_kwargs = {"Zmax": 0.6, "p_up2": 0.5} if crop_kwargs is None else crop_kwargs
        self.season_length = season_length
        self.informed = informed
        self.remember_start = remember_start
        self.stress_memory = stress_memory
        self.sensor_noise = sensor_noise
        self.stress_margin = stress_margin
        self.yield_weight = yield_weight
        self.render_mode = render_mode
        self.fao_crop = CropParams()   # the Kc curve the detector assumes (farmer's knowledge)

        self.action_space = spaces.Discrete(len(self.IRRIGATION_LEVELS))
        low = np.zeros(5, dtype=np.float32)
        high = np.array([1.0, 15.0, 200.0, 200.0, 1.0], dtype=np.float32) / self.OBS_SCALE
        extra = (1 if remember_start else 0) + (2 if stress_memory else 0) + (3 if informed else 0)
        low = np.concatenate([low, np.zeros(extra, dtype=np.float32)])
        high = np.concatenate([high, np.ones(extra, dtype=np.float32)])
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.model = None
        self.weather = None
        self.soil = None
        self.day = 0
        self.total_irrigation = 0.0
        self.theta_read = 0.0
        self.theta_start = 0.0
        self.stress_seen = 0.0
        self.theta_stress = 0.0
        self.stress_day = -1
        self.detect_true_ks = 1.0

    # Soil statistics over the top ROOT_DEPTH_M (same quantity the FAO-56 sensor reads)
    def _root_weights(self):
        dz = self.soil.profile["dz"].to_numpy(dtype=float)
        top = np.cumsum(dz) - dz
        overlap = np.clip(np.minimum(top + dz, self.ROOT_DEPTH_M) - top, 0.0, None)
        return overlap / overlap.sum()

    def _wmean(self, values):
        return float(np.dot(self._w, np.asarray(values, dtype=float)))

    def _read_sensor(self):
        """Mean water content over the root zone, plus random sensor noise."""
        theta = self._wmean(self.model._init_cond.th)
        if self.sensor_noise > 0.0:
            theta = float(np.clip(theta + self.np_random.normal(0.0, self.sensor_noise), 0.0, 1.0))
        return theta

    @property
    def theta_stress_true(self):
        """Stress threshold by the FAO-56 definition (p = 0.5), to measure B's error."""
        wp, fc = self._soil_info[0] * 0.5, self._soil_info[1] * 0.5
        return fc - 0.5 * (fc - wp)

    # gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.weather = self.weather_options[self.np_random.integers(len(self.weather_options))]
        self.soil = self.soil_options[self.np_random.integers(len(self.soil_options))]
        self.weather = self.weather.reset_index(drop=True)
        start = pd.Timestamp(self.weather["Date"].iloc[0])
        end = pd.Timestamp(self.weather["Date"].iloc[-1])
        crop = Crop(self.crop_name, planting_date=start.strftime("%m/%d"), **self.crop_kwargs)

        self.model = AquaCropModel(
            start.strftime("%Y/%m/%d"), end.strftime("%Y/%m/%d"), self.weather, self.soil, crop,
            irrigation_management=IrrigationManagement(irrigation_method=5),
            initial_water_content=InitialWaterContent(value=["FC"]),
        )
        # _initialize() sets everything up WITHOUT simulating a day (run_model() would
        # simulate day 0 and shift every observation by one day; num_steps=0 raises).
        self.model._initialize()
        self._w = self._root_weights()
        prof = self.soil.profile
        self._soil_info = np.array([self._wmean(prof["th_wp"]) / 0.5,
                                    self._wmean(prof["th_fc"]) / 0.5,
                                    self._wmean(prof["tau"])], dtype=np.float32)
        self.day, self.total_irrigation = 0, 0.0
        self.theta_read = self._read_sensor()
        self.theta_start = self.theta_read
        self.stress_seen, self.theta_stress = 0.0, 0.0
        self.stress_day, self.detect_true_ks = -1, 1.0
        return self._get_obs(), {}

    def _detect_stress(self, theta_before, theta_after, rain, irrigation, et0, true_ks):
        """Same single-day detector as IrrigationEnv._detect_stress (stress_window_mm = 0).

        On a dry day below the day-0 level, the drop in moisture is the water the crop used.
        If it used clearly less than Kc x ET0 (FAO-56 crop curve), the crop is stressed.
        true_ks is only stored to count false alarms afterwards; the agent never sees it.
        """
        if rain > 0.0 or irrigation > 0.0 or theta_before > self.theta_start:
            return
        potential = self.fao_crop.kc(self.day) * et0
        if potential < 0.1:
            return
        used = (theta_before - theta_after) * self.ROOT_DEPTH_M * 1000.0
        if used < (1.0 - self.stress_margin) * potential:
            self.stress_seen = 1.0
            self.theta_stress = theta_before
            self.stress_day = self.day
            self.detect_true_ks = true_ks

    def step(self, action):
        irrigation = self.IRRIGATION_LEVELS[int(action)]
        self.total_irrigation += irrigation
        tc = self.model._clock_struct.time_step_counter
        rain_today = float(self.weather["Precipitation"].iloc[tc])
        et0 = float(self.weather["ReferenceET"].iloc[tc])
        theta_before = self.theta_read

        self.model._param_struct.IrrMngt.depth = irrigation   # method 5 applies this today
        self.model.run_model(initialize_model=False, num_steps=1)

        flux = self.model._outputs.water_flux
        row = flux[tc] if isinstance(flux, np.ndarray) else flux.iloc[tc].to_numpy()
        tr, trpot = row[_TR], row[_TRPOT]
        ks = 1.0 if trpot < 1e-6 else float(np.clip(tr / trpot, 0.0, 1.0))
        drainage = float(row[_DEEP])

        terminated = bool(self.model._clock_struct.model_is_finished)
        if not terminated:
            self.theta_read = self._read_sensor()
            if self.stress_memory and self.stress_seen == 0.0:
                self._detect_stress(theta_before, self.theta_read, rain_today, irrigation, et0, ks)
        self.day += 1

        # same terms/weights as IrrigationEnv._compute_reward
        reward = -(0.02 * irrigation + 2.0 * (1.0 - ks) + 0.02 * drainage)
        info = {"irrigation": irrigation, "irrigation_total": self.total_irrigation,
                "ks": ks, "drainage": drainage}
        if terminated:
            fs = self.model._outputs.final_stats
            dry_yield = float(fs["Dry yield (tonne/ha)"].iloc[-1]) if len(fs) else 0.0
            info["dry_yield"] = dry_yield
            reward += self.yield_weight * dry_yield
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            obs = self._get_obs()
        return obs, reward, terminated, False, info

    def _get_obs(self):
        d = min(self.model._clock_struct.time_step_counter, len(self.weather) - 1)
        et0 = float(self.weather["ReferenceET"].iloc[d])
        rain_today = float(self.weather["Precipitation"].iloc[d])
        rain_tmrw = float(self.weather["Precipitation"].iloc[d + 1]) if d + 1 < len(self.weather) else 0.0
        progress = min(d / self.season_length, 1.0)
        obs = np.array([self.theta_read, et0, rain_today, rain_tmrw, progress],
                       dtype=np.float32) / self.OBS_SCALE
        if self.remember_start:
            obs = np.concatenate([obs, np.array([min(self.theta_start / 0.5, 1.0)], dtype=np.float32)])
        if self.stress_memory:
            obs = np.concatenate([obs, np.array([self.stress_seen, min(self.theta_stress / 0.5, 1.0)],
                                                dtype=np.float32)])
        if self.informed:
            obs = np.concatenate([obs, self._soil_info])
        return obs.astype(np.float32)

    def render(self):
        if self.render_mode == "human":
            print(f"day={self.day} irrigation_total={self.total_irrigation:.1f} mm")

    def close(self):
        self.model = None