"""Simple production forecasts, one day ahead, as baselines for later models.

All forecasts take a half-hourly production series (pandas Series with a
DatetimeIndex, 48 values a day) and return a series on the same index:
the forecast for each half-hour, made without looking at that day.

    forecast_persistence          same half-hour yesterday
    forecast_climatology          average of the same half-hour in the same month (training days only)
    forecast_clear_sky_yesterday  cloudless-sky curve of today x how clear yesterday was

`score` compares a forecast with the truth. `synthetic_production` makes a
series from SolarProductionDynamics, so the forecasts can be tried before
real data exists.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

STEPS_PER_DAY = 48


def synthetic_production(dynamics, start, days: int) -> pd.Series:
    """Production of a dynamics (e.g. SolarProductionDynamics) on every half-hour of `days` days."""
    index = pd.date_range(pd.Timestamp(start), periods=days * STEPS_PER_DAY, freq="30min")
    return pd.Series([dynamics.get_value(datetime=t) for t in index], index=index, name="Production")


def clear_sky_series(dynamics, index: pd.DatetimeIndex) -> pd.Series:
    """What the same panels would give under a cloudless sky (no ageing, no clouds)."""
    return pd.Series([dynamics.clear_sky_value(t) for t in index], index=index)


def forecast_persistence(y: pd.Series) -> pd.Series:
    """Each half-hour = the same half-hour yesterday."""
    return y.shift(STEPS_PER_DAY)


def forecast_climatology(y: pd.Series, train_end) -> pd.Series:
    """Average of the same half-hour in the same month, learned on days before `train_end`."""
    train = y[y.index < pd.Timestamp(train_end)]
    slot = lambda idx: idx.hour * 2 + idx.minute // 30
    table = train.groupby([train.index.month, slot(train.index)]).mean()
    keys = pd.MultiIndex.from_arrays([y.index.month, slot(y.index)])
    return pd.Series(table.reindex(keys).values, index=y.index)


def daily_clearness(y: pd.Series, clear_sky: pd.Series) -> pd.Series:
    """Energy made in a day / energy a cloudless sky would have given (one value per day)."""
    made = y.resample("D").sum()
    possible = clear_sky.resample("D").sum()
    return (made / possible.replace(0, np.nan)).clip(0, 1.2)


def forecast_clear_sky_yesterday(y: pd.Series, clear_sky: pd.Series) -> pd.Series:
    """Cloudless-sky output today x how clear yesterday was."""
    k = daily_clearness(y, clear_sky).shift(1)
    return clear_sky * k.reindex(y.index.normalize()).values


def score(y: pd.Series, forecast: pd.Series, mask: Optional[pd.Series] = None) -> Dict[str, float]:
    """MAE per half-hour, and MAE as % of the average daytime output (nMAE).

    Half-hours where the forecast is missing (e.g. the first day of persistence) are skipped.
    """
    ok = forecast.notna()
    if mask is not None:
        ok &= mask.reindex(y.index).fillna(False).astype(bool)
    err = (y[ok] - forecast[ok]).abs()
    daytime = y[ok] > 0
    mean_day = y[ok][daytime].mean()
    return {"mae": float(err.mean()),
            "nmae_daytime_pct": float(100 * err[daytime].mean() / mean_day) if mean_day > 0 else float("nan"),
            "bias": float((forecast[ok] - y[ok]).mean()),
            "n": int(ok.sum())}
