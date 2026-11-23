import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from aquacrop import AquaCropModel, Crop, InitialWaterContent, Soil, IrrigationManagement


# AquaCrop requires a DataFrame with: ['MinTemp', 'MaxTemp', 'Precipitation', 'ReferenceET', 'Date']

# Helper Functions
def soil_from_params(theta_wp, theta_fc, theta_sat, drain_rate, dz=None):
    # AquaCrop soil built from the values of FAO-56 SoilParams.
    # Aquacrop drainage characteristic: tau = 0.0866 * Ksat^0.35 , [0,1]
    if dz is None:
        dz = [0.1]*12
    soil = Soil("custom", dz=dz)
    tau = float(np.clip(drain_rate, 0.01, 1.0))
    ksat = (tau / 0.0866)**(1.0/0.35)
    soil.add_layer(sum(dz), theta_wp, theta_fc, theta_sat, ksat, 100) # penetrability = 100
    return soil

def make_weather_df(rain, et0, tmin, tmax, start_date):
    # Temperatures are a requirement for Aquacrop (growing degree days): Aquacrop weather fram extracted from daily arrays.
    # Since FAO-56 seasons only have (rain, et0), load their tmin and tmax from OpenMeteo.
    # Extra 'tail' days are added after season_length because the crop should reach maturity
    #(Aquacrop ends the episode at harvest, not at on a fixed date)
    n = len(rain)
    return pd.DataFrame({
        "MinTemp": np.asarray(tmin, dtype=float),
        "MaxTemp": np.asarray(tmax, dtype=float),
        "Precipitation": np.asarray(rain, dtype=float),
        "ReferenceET": np.asarray(et0, dtype=float),
        "Date": pd.date_range(start_date, periods=n),
    })

# water_flux column indices (AquaCrop_OSPy per day output arary)
"""
drainage term in reward, stress signal (ks = _Tr/_TrPOT)
"""
_DEEP, _TR, _TRPOT = 9, 15, 16

class AquacropIrrigationEnv(gym.Env):
    IRRIGATION_LEVELS = [0.0, 5.0, 10.0, 15.0, 20.0]
    OBS_SCALE = np.array([0.5, 10.0, 50.0, 50.0, 1.0], dtype=np.float32)
    ROOT_DEPTH_M = 0.6                     # same fixed 0.6 m sensor depth as IrrigationEnv.ROOT_DEPTH_MM
    metadata = {"render_modes": ["human"]} # "human": Environment continuosly rendered in display or terminal
    

    # render_mode=None instead of "human" in order to avoid rendering during training.
    def __init__(self, soil_options: list, weather_options: list, crop_name: str = "Maize",
                season_length: int = 125, informed: bool = False, yield_weight: float = 0.0,
                crop_kwargs = None, render_mode = None):

        """
        soil_options: list of aquacrop Soil objects (see soil_from_params); one per episode
        weather_options: list of DataFrames from make_weather_df; one per episode.
            The first date is the planting date and the simulation start.
        season_length: SAME value as CropParams.season_length (used for season_progress only)
        informed: add [theta_wp, theta_fc, drain_rate] to the observation (8-dim vs 5-dim)
        yield_weight: reward += yield_weight * dry yield (t/ha) at harvest. 0.0 keeps the
            reward identical in form to IrrigationEnv; raise it in a second fine-tuning
            stage to optimise yield directly.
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
        self.yield_weight = yield_weight
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(len(self.IRRIGATION_LEVELS))
        low = np.zeros(5, dtype=np.float32)
        high = np.array([1.0, 15.0, 200.0, 200.0, 1.0], dtype=np.float32) / self.OBS_SCALE
        if informed:
            low = np.concatenate([low, np.zeros(3, dtype=np.float32)])
            high = np.concatenate([high, np.ones(3, dtype=np.float32)])
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.model = None
        self.weather = None
        self.soil = None
        self.day = 0
        self.total_irrigation = 0.0
    
    # Soil statistics over the top ROOT_DEPTH_M (same quantity the FAO-56 sensor reads : avg. volumetric water content)
    def _root_weights(self):
        dz = self.soil.profile["dz"].to_numpy(dtype=float)
        top = np.cumsum(dz) - dz
        overlap = np.clip(np.minimum(top + dz, self.ROOT_DEPTH_M) - top, 0.0, None)
        return overlap / overlap.sum()

    def _wmean(self, values):
        return float(np.dot(self._w, np.asarray(values, dtype=float)))

    def _theta(self):
        return self._wmean(self.model._init_cond.th)


    # gym API
    def reset(self, seed = None, options = None):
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
        return self._get_obs(), {}

    def step(self, action):
        irrigation = self.IRRIGATION_LEVELS[int(action)]
        self.total_irrigation += irrigation
        tc = self.model._clock_struct.time_step_counter
        self.model._param_struct.IrrMngt.depth = irrigation   # method 5 applies this today
        self.model.run_model(initialize_model=False, num_steps=1)
        self.day += 1

        flux = self.model._outputs.water_flux
        row = flux[tc] if isinstance(flux, np.ndarray) else flux.iloc[tc].to_numpy()
        tr, trpot = row[_TR], row[_TRPOT]
        ks = 1.0 if trpot < 1e-6 else float(np.clip(tr / trpot, 0.0, 1.0))
        drainage = float(row[_DEEP])
        # same terms/weights as IrrigationEnv._compute_reward
        reward = -(0.02 * irrigation + 2.0 * (1.0 - ks) + 0.02 * drainage)

        terminated = bool(self.model._clock_struct.model_is_finished)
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
        obs = np.array([self._theta(), et0, rain_today, rain_tmrw, progress],
                       dtype=np.float32) / self.OBS_SCALE
        if self.informed:
            obs = np.concatenate([obs, self._soil_info])
        return obs.astype(np.float32)

    def render(self):
        if self.render_mode == "human":
            print(f"day={self.day} irrigation_total={self.total_irrigation:.1f} mm")

    def close(self):
        self.model = None
