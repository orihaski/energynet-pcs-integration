import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict
from energy_net.common import defs
from energy_net.foundation.dynamics import EnergyDynamics
from energy_net.common.utils import load_data_from_yaml, interpolate_value
from energy_net.grid_entities.production.solar_geometry import (
    DEFAULT_LATITUDE, DEFAULT_LONGITUDE, clear_sky_irradiance,
)

class ProductionDynamics(EnergyDynamics):
    """
    Unified class for defining and handling energy production patterns and dynamics.
    """

    def __init__(self, params: Dict[str, float]):
        """
        Initializes the dynamics with a specific configuration.

        Args:
            params (Dict[str, float]): Configuration dictionary for the pattern.
        """
        self.params = self._validate_and_prepare_params(params)
    def _validate_and_prepare_params(self, params: Dict[str, float]) -> Dict[str, float]:
        """
        Default implementation for validating and preparing parameters.
        Subclasses can override this if specific validation is needed.

        Args:
            params (Dict[str, float]): Input parameters for the dynamics.

        Returns:
            Dict[str, float]: The same parameters without modification.
        """
        return params        

    def reset(self) -> None:
        """
        Resets the internal state of the dynamics.
        """
        pass

    @abstractmethod
    def get_value(self, **kwargs) -> float:
        """
        Retrieves the current production value.

        Args:
            **kwargs:
                - time (float): Current time as a fraction of the day (0.0 to 1.0).

        Returns:
            float: The calculated production value.
        """
        pass



class ConstantProductionDynamics(ProductionDynamics):
    """
    Production pattern with a constant value throughout the day.
    Useful for scenarios where energy usage does not fluctuate with time.
    """

    def get_value(self, **kwargs) -> float:
        time = kwargs.get('time', 0.0)
        return self.params.get('base_load', defs.DEFAULT_PROD_BASE_LOAD)

class DoublePeakProductionDynamics(ProductionDynamics):
    """
    Production pattern with two distinct peaks during the day:
    one in the morning and one in the evening. The sharpness of peaks
    and their amplitude can be adjusted.
    """
    def get_value(self, **kwargs) -> float:
        time = kwargs.get('time', 0.0)
        base_load = self.params.get('base_load', defs.DEFAULT_PROD_BASE_LOAD)
        amplitude = self.params.get('amplitude', defs.DEFAULT_PROD_AMPLITUDE)
        morning_peak = self.params.get('morning_peak', defs.DEFAULT_PROD_MORNING_PEAK)
        evening_peak = self.params.get('evening_peak', defs.DEFAULT_PROD_EVENING_PEAK)
        peak_sharpness = self.params.get('peak_sharpness', defs.DEFAULT_PROD_PEAK_SHARPNESS)

        morning_factor = np.exp(-peak_sharpness * ((time - morning_peak) ** 2))
        evening_factor = np.exp(-peak_sharpness * ((time - evening_peak) ** 2))
        return base_load + amplitude * (morning_factor + evening_factor)

class LinearGrowthProductionDynamics(ProductionDynamics):
    """
    Production pattern that grows linearly over time.
    Models scenarios where energy demand steadily increases during the day.
    """
    def get_value(self, **kwargs) -> float:
        time = kwargs.get('time', 0.0)
        base_load = self.params.get('base_load', defs.DEFAULT_PROD_BASE_LOAD)
        growth_factor = self.params.get('growth_factor', defs.DEFAULT_PROD_GROWTH_FACTOR)
        return base_load + base_load * time * growth_factor


class GMMProductionDynamics(ProductionDynamics):
    """
    Production pattern modeled as a sum of two Gaussian peaks.
    Each peak has a configurable center (peak time), width, and height,
    allowing for flexible modeling of complex daily production profiles.
    """
    def get_value(self, **kwargs) -> float:
        time = kwargs.get('time', 0.0)

        peak_production1 = self.params.get('peak_production1', defs.DEFAULT_PROD_PEAK1)
        peak_time1 = self.params.get('peak_time1', defs.DEFAULT_PROD_PEAK_TIME1)
        width1 = self.params.get('width1', defs.DEFAULT_PROD_WIDTH1)
        peak_production2 = self.params.get('peak_production2', defs.DEFAULT_PROD_PEAK2)
        peak_time2 = self.params.get('peak_time2', defs.DEFAULT_PROD_PEAK_TIME2)
        width2 = self.params.get('width2', defs.DEFAULT_PROD_WIDTH2)

        production1 = peak_production1 * np.exp(-((time - peak_time1) ** 2) / (2 * (width1 ** 2)))
        production2 = peak_production2 * np.exp(-((time - peak_time2) ** 2) / (2 * (width2 ** 2)))
        return production1 + production2


class DataDrivenProductionDynamics(ProductionDynamics):
    """
    Production pattern based on external data loaded from a file.
    Interpolates values between data points and applies an optional scaling factor.
    Useful for replicating measured or historical production profiles.

    The file holds one day (time of day -> value). The environment passes
    `time` in days since the start of the data, so only the time of day
    (the fractional part) is used: day 3 at 06:00 reads the 06:00 value.
    The file is read and checked once, when the dynamics is created.
    """
    def __init__(self, params: Dict[str, float]):
        super().__init__(params)
        self.data_file = self.params.get('data_file')
        if not self.data_file:
            raise ValueError("No data file specified for DATA_DRIVEN pattern")
        self.scale_factor = self.params.get('scale_factor', defs.DEFAULT_PROD_SCALE_FACTOR)
        self.production_data = _load_production_data(self.data_file)
        if not self.production_data:
            raise ValueError(f"No production data found in {self.data_file}")

    def get_value(self, **kwargs) -> float:
        time = float(kwargs.get('time', 0.0) or 0.0)
        time_of_day = time % 1.0
        return _interpolate_production(time_of_day, self.production_data) * self.scale_factor

class SolarProductionDynamics(ProductionDynamics):
    """
    Rooftop solar panels: output follows the sun's position at the real date and hour.

    Output per half-hour = capacity x performance_ratio x (sunlight / 1000 W/m2),
    with sunlight from a cloudless sky at the middle of the half-hour. So it is
    0 at night, highest around noon, and higher in summer than in winter.

    params (all optional):
        capacity:          output per half-hour at 1000 W/m2 of sunlight (default 8.0)
        performance_ratio: share that survives wiring, inverter and other losses (default 0.85)
        latitude, longitude: location (default London, where the consumption data is from)
        start_date:        the date of time == 0, used only when the environment
                           does not pass the date (default 2025-07-09, the first
                           day of the repo's test data)
        step_minutes:      length of a step (default 30)

    Clouds (Solar2). Each day gets a clearness k between 0 and 1 (share of the
    cloudless-sky light that gets through), and each half-hour a small jump
    around it. The weather depends only on (seed, date): the same seed gives
    the same weather, whatever order the days are asked in.
        clouds:               False = cloudless sky every day (default True)
        clearness_mean:       average daily clearness (default 0.58), a number
                              or a {month: value} dict
        clearness_std:        spread of daily clearness (default 0.22), number or dict
        day_persistence:      how much today's clearness follows yesterday's,
                              0 = independent days, 1 = the same forever (default 0.3)
        intraday_sigma:       size of the half-hour jumps (default 0.15, 0 = none)
        intraday_persistence: how much one half-hour follows the last (default 0.7)
        seed:                 random seed (default 0)

    Capacity fade (Solar3). Panels lose a little output every year:
        degradation_per_year: share lost per year (default 0.005 = 0.5%, the
                              usual figure for silicon PV; 0 = no ageing)
        install_date:         when the panels were new (default = start_date)
    Output is multiplied by (1 - degradation_per_year) ** years since install_date.

    get_value(datetime=..., time=...): uses `datetime` (the start of the half-hour)
    when given, otherwise start_date + `time` days.
    """
    DEFAULT_START_DATE = "2025-07-09"
    WEATHER_ANCHOR = pd.Timestamp("2000-01-01")   # day 0 of the cloud chain

    def __init__(self, params: Dict[str, float] = None):
        super().__init__(params or {})
        p = self.params
        self.capacity = float(p.get('capacity', 8.0))
        self.performance_ratio = float(p.get('performance_ratio', 0.85))
        self.latitude = float(p.get('latitude', DEFAULT_LATITUDE))
        self.longitude = float(p.get('longitude', DEFAULT_LONGITUDE))
        self.start_date = pd.Timestamp(p.get('start_date', self.DEFAULT_START_DATE))
        self.step = pd.Timedelta(minutes=float(p.get('step_minutes', 30)))
        if self.capacity < 0 or not 0 < self.performance_ratio <= 1:
            raise ValueError("capacity must be >= 0 and performance_ratio in (0, 1].")

        self.clouds = bool(p.get('clouds', True))
        self.clearness_mean = p.get('clearness_mean', 0.58)
        self.clearness_std = p.get('clearness_std', 0.22)
        self.day_persistence = float(p.get('day_persistence', 0.3))
        self.intraday_sigma = float(p.get('intraday_sigma', 0.15))
        self.intraday_persistence = float(p.get('intraday_persistence', 0.7))
        self.seed = int(p.get('seed', 0))
        for name in ('day_persistence', 'intraday_persistence'):
            if not 0.0 <= getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be in [0, 1).")
        if self.intraday_sigma < 0:
            raise ValueError("intraday_sigma must be >= 0.")
        self.degradation_per_year = float(p.get('degradation_per_year', 0.005))
        if not 0.0 <= self.degradation_per_year < 1.0:
            raise ValueError("degradation_per_year must be in [0, 1).")
        self.install_date = pd.Timestamp(p.get('install_date', self.start_date))
        self._day_z = np.zeros(0)         # the daily chain, day 0 = WEATHER_ANCHOR
        self._slot_noise = {}             # day index -> 48 half-hour multipliers

    # ---------------- clouds ---------------- #
    @staticmethod
    def _by_month(value, month: int) -> float:
        return float(value[month]) if isinstance(value, dict) else float(value)

    def _day_index(self, when: pd.Timestamp) -> int:
        day = (pd.Timestamp(when).normalize() - self.WEATHER_ANCHOR).days
        if day < 0:
            raise ValueError(f"Dates before {self.WEATHER_ANCHOR.date()} are not supported.")
        return day

    def _daily_z(self, day: int) -> float:
        """A standard-normal value per day, where each day leans on the one before (AR(1))."""
        if day >= len(self._day_z):
            rho = self.day_persistence
            new = np.empty(day + 1 - len(self._day_z))
            z = self._day_z[-1] if len(self._day_z) else 0.0
            for i in range(len(new)):
                d = len(self._day_z) + i
                e = np.random.default_rng([self.seed, d]).standard_normal()
                z = e if d == 0 else rho * z + np.sqrt(1.0 - rho ** 2) * e
                new[i] = z
            self._day_z = np.concatenate([self._day_z, new])
        return float(self._day_z[day])

    def daily_clearness(self, when: pd.Timestamp) -> float:
        """Clearness of the whole day: mean + std x z, kept between 0.05 and 1."""
        month = pd.Timestamp(when).month
        mean = self._by_month(self.clearness_mean, month)
        std = self._by_month(self.clearness_std, month)
        return float(np.clip(mean + std * self._daily_z(self._day_index(when)), 0.05, 1.0))

    def _half_hour_noise(self, day: int) -> np.ndarray:
        if day not in self._slot_noise:
            sigma, rho = self.intraday_sigma, self.intraday_persistence
            if sigma == 0:
                noise = np.ones(48)
            else:
                e = np.random.default_rng([self.seed, day, 1]).standard_normal(48)
                z = np.empty(48)
                z[0] = e[0]
                for i in range(1, 48):
                    z[i] = rho * z[i - 1] + np.sqrt(1.0 - rho ** 2) * e[i]
                noise = np.exp(sigma * z - sigma ** 2 / 2.0)     # average 1
            self._slot_noise[day] = noise
        return self._slot_noise[day]

    def clearness(self, when: pd.Timestamp) -> float:
        """Share of the cloudless-sky light that reaches the panel in this half-hour."""
        if not self.clouds:
            return 1.0
        when = pd.Timestamp(when)
        slot = (when.hour * 60 + when.minute) // 30
        k = self.daily_clearness(when) * self._half_hour_noise(self._day_index(when))[slot]
        return float(np.clip(k, 0.0, 1.0))

    def step_start(self, **kwargs) -> pd.Timestamp:
        """The date and time of the step: from the environment, or start_date + time."""
        when = kwargs.get('datetime')
        if when is not None:
            return pd.Timestamp(when)
        return self.start_date + pd.Timedelta(days=float(kwargs.get('time', 0.0) or 0.0))

    def clear_sky_value(self, when: pd.Timestamp) -> float:
        """Output of this half-hour under a cloudless sky."""
        middle = pd.Timestamp(when) + self.step / 2
        sunlight = clear_sky_irradiance(middle, self.latitude, self.longitude)[0]
        return float(self.capacity * self.performance_ratio * sunlight / 1000.0)

    # ---------------- ageing ---------------- #
    def health(self, when: pd.Timestamp) -> float:
        """Share of the original output the panels still give (1.0 when new)."""
        when = pd.Timestamp(when)
        if when.tzinfo is not None:
            when = when.tz_convert(None)  # compare as naive UTC, like install_date
        years = (when - self.install_date) / pd.Timedelta(days=365.25)
        return float((1.0 - self.degradation_per_year) ** max(years, 0.0))

    def get_value(self, **kwargs) -> float:
        when = self.step_start(**kwargs)
        clear = self.clear_sky_value(when)
        if clear <= 0.0:
            return 0.0
        return clear * self.clearness(when) * self.health(when)


def _load_production_data(data_file: str) -> Dict[float, float]:
    """
    Load production data from a YAML file.

    Args:
        data_file: Path to the YAML file.

    Returns:
        Dictionary mapping time fractions to production values.
    """
    return load_data_from_yaml(data_file, defs.PRODUCTION_DATA)


def _interpolate_production(time_fraction: float, production_data: Dict[float, float]) -> float:
    """
    Interpolate the production value based on time fraction.

    Args:
        time_fraction: Current time as a fraction of the day (0.0 to 1.0).
        production_data: Dictionary mapping time fractions to production values.

    Returns:
        Interpolated production value.
    """
    return interpolate_value(time_fraction, production_data)

# Add a new function to get raw production data for a file
def get_raw_production_data(data_file: str) -> Dict[float, float]:
    """
    Get raw production data from a file without any processing.
    This is useful for visualization purposes.

    Args:
        data_file: Path to the YAML file containing production data

    Returns:
        Dictionary mapping time fractions to production values
    """
    return _load_production_data(data_file)