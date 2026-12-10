"""AquaCrop environment whose moisture sensor sits at ONE depth, like a real buried sensor.

The original AquacropIrrigationEnv reports the average water content of the whole 0.6 m root
zone. A real sensor measures one spot. This subclass reports only the soil layers between
sensor_depth = (top, bottom) in metres, e.g. (0.2, 0.3) = a sensor buried at 20-30 cm.
Everything else (soil, crop, weather, reward, observation layout) is unchanged, so the
trained agents can be run on it without retraining. The original env file is not touched.
"""
import numpy as np

from simulator.aquacrop_irrigation_env import AquacropIrrigationEnv


class PointSensorAquacropEnv(AquacropIrrigationEnv):
    def __init__(self, *args, sensor_depth=None, **kwargs):
        """sensor_depth: (top, bottom) in metres; or a list of such ranges for several sensors whose
        readings are averaged; or None for the root-zone average (as trained)."""
        self.sensor_depth = sensor_depth
        super().__init__(*args, **kwargs)

    def _sensor_weights(self):
        """Weight of each soil layer in the reading. sensor_depth is one (top, bottom) range, or a list
        of ranges = several sensors at different depths whose readings are averaged (a profile probe)."""
        dz = self.soil.profile["dz"].to_numpy(dtype=float)
        top = np.cumsum(dz) - dz
        ranges = [self.sensor_depth] if np.isscalar(self.sensor_depth[0]) else list(self.sensor_depth)
        weights = np.zeros_like(dz)
        for lo, hi in ranges:
            overlap = np.clip(np.minimum(top + dz, hi) - np.maximum(top, lo), 0.0, None)
            if overlap.sum() <= 0.0:
                raise ValueError(f"sensor depth {(lo, hi)} is outside the soil profile")
            weights += overlap / overlap.sum() / len(ranges)
        return weights

    def _read_sensor(self):
        if self.sensor_depth is None:
            return super()._read_sensor()
        theta = float(np.dot(self._sensor_weights(), np.asarray(self.model._init_cond.th, dtype=float)))
        if self.sensor_noise > 0.0:
            theta = float(np.clip(theta + self.np_random.normal(0.0, self.sensor_noise), 0.0, 1.0))
        return theta
