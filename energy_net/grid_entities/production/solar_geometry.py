"""Where the sun is, and how much light a cloudless sky gives.

Plain numpy, works on one timestamp or many. Times are UTC (the consumption
data has no daylight-saving jumps, so it is treated as UTC too).
"""
import numpy as np
import pandas as pd

# Default location: London, where the household consumption data comes from.
DEFAULT_LATITUDE = 51.51
DEFAULT_LONGITUDE = -0.13


def _to_index(times) -> pd.DatetimeIndex:
    if isinstance(times, (str, pd.Timestamp)) or not hasattr(times, '__len__'):
        times = [times]
    idx = pd.DatetimeIndex(pd.to_datetime(times))
    if idx.tz is not None:
        idx = idx.tz_convert('UTC').tz_localize(None)
    return idx


def cos_zenith(times, latitude: float = DEFAULT_LATITUDE, longitude: float = DEFAULT_LONGITUDE) -> np.ndarray:
    """Cosine of the sun's angle from straight up (1 = overhead, 0 = horizon), 0 at night.

    NOAA's approximation: the day of the year gives the sun's declination
    (the season) and the equation of time; the hour and longitude give the
    hour angle (the time of day).
    """
    idx = _to_index(times)
    doy = idx.dayofyear.values.astype(float)
    hour = idx.hour.values + idx.minute.values / 60.0 + idx.second.values / 3600.0
    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0 + (hour - 12.0) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
                       - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma))
    declination = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
                   - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
                   - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma))
    solar_minutes = hour * 60.0 + eqtime + 4.0 * longitude
    hour_angle = np.radians(solar_minutes / 4.0 - 180.0)
    phi = np.radians(latitude)
    cz = np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.cos(hour_angle)
    return np.clip(cz, 0.0, None)


def clear_sky_irradiance(times, latitude: float = DEFAULT_LATITUDE,
                         longitude: float = DEFAULT_LONGITUDE) -> np.ndarray:
    """Sunlight on flat ground under a cloudless sky, W/m2 (Haurwitz model)."""
    cz = cos_zenith(times, latitude, longitude)
    out = np.zeros_like(cz)
    up = cz > 0.01
    out[up] = 1098.0 * cz[up] * np.exp(-0.057 / cz[up])
    return out
