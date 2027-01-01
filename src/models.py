"""Forecasting models for weekly Ghana COVID-19 cases.

Every forecaster takes a weekly Series with a DatetimeIndex and a horizon in
weeks, and returns a DataFrame with columns mean, lo, hi. Those three columns
are case counts: the point forecast and the 95% prediction interval.

All models are fit on log(1 + cases) and back-transformed with expm1. Forecasts
are floored at zero because a negative case count is not meaningful.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg, ar_select_order
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .config import SEASONAL_PERIOD_WEEKS, WEEKLY_FREQUENCY

# AIC search is capped at 8 weeks: two months of lags is enough for this series
# and keeps the AutoReg fit stable on the shorter early training windows.
MAX_AR_LAG = 8
# Holt-Winters has no simple closed-form interval after the log transform, so
# the 95% band is the 2.5 and 97.5 percentiles of simulated future paths.
N_SIMULATED_PATHS = 500
# Fixed seed so a rerun matches the saved interval bounds.
SIMULATION_SEED = 0


def future_week_index(train: pd.Series, horizon: int) -> pd.DatetimeIndex:
    """Week-ending dates for the next `horizon` Sundays after the training series."""
    start = train.index[-1] + pd.Timedelta(weeks=1)
    return pd.date_range(start, periods=horizon, freq=WEEKLY_FREQUENCY)


def back_transform_forecast(mean, lo, hi, index) -> pd.DataFrame:
    """Map a log-scale forecast and interval back to case counts, floored at zero."""
    forecast = pd.DataFrame({"mean": mean, "lo": lo, "hi": hi}, index=index)
    return np.expm1(forecast).clip(lower=0.0)


def _log_series(train: pd.Series) -> pd.Series:
    """log(1 + cases) with the weekly frequency set, as statsmodels expects."""
    log_cases = pd.Series(np.log1p(train.to_numpy()), index=train.index)
    log_cases.index.freq = WEEKLY_FREQUENCY
    return log_cases


def forecast_naive(train: pd.Series, horizon: int) -> pd.DataFrame:
    """Baseline: repeat the last observed week.

    The interval is a random-walk band on the log scale. The standard deviation
    is the in-sample one-step change in log(1 + cases); the band widens with
    the square root of the horizon, then is back-transformed.
    """
    log_cases = np.log1p(train.to_numpy())
    step_sd = float(np.std(np.diff(log_cases), ddof=1))
    horizon_steps = np.arange(1, horizon + 1)
    mean = np.full(horizon, log_cases[-1])
    half_width = 1.96 * step_sd * np.sqrt(horizon_steps)
    return back_transform_forecast(
        mean, mean - half_width, mean + half_width, future_week_index(train, horizon)
    )


def fit_holt_winters(
    train: pd.Series,
    horizon: int,
    trend,
    damped,
    seasonal=None,
    seasonal_periods=None,
) -> pd.DataFrame:
    """Fit one Holt-Winters specification and return a count-scale forecast.

    Trend variants use additive damped trend. Damping keeps the trend from
    racing away after a wave, which undamped trend did on this series.
    Intervals come from additive-error simulation on the log scale. The point
    forecast is the model's own forecast, not the simulation mean. If a
    simulated percentile falls on the wrong side of that point, the interval
    is widened so it still contains the published mean.
    """
    log_cases = _log_series(train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            log_cases,
            trend=trend,
            damped_trend=damped,
            seasonal=seasonal,
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        )
        fitted = model.fit()
        simulated = fitted.simulate(
            horizon,
            repetitions=N_SIMULATED_PATHS,
            error="add",
            random_state=SIMULATION_SEED,
        )
    simulated = np.asarray(simulated)
    mean = np.asarray(fitted.forecast(horizon))
    lo, hi = np.percentile(simulated, [2.5, 97.5], axis=1)
    return back_transform_forecast(
        mean,
        np.minimum(lo, mean),
        np.maximum(hi, mean),
        future_week_index(train, horizon),
    )


def forecast_hw_level(train: pd.Series, horizon: int) -> pd.DataFrame:
    """Holt-Winters with level only (simple exponential smoothing)."""
    return fit_holt_winters(train, horizon, trend=None, damped=False)


def forecast_hw_damped(train: pd.Series, horizon: int) -> pd.DataFrame:
    """Holt-Winters with additive damped trend and no seasonality."""
    return fit_holt_winters(train, horizon, trend="add", damped=True)


def forecast_hw_seasonal(train: pd.Series, horizon: int) -> pd.DataFrame:
    """Holt-Winters with additive damped trend and an annual additive seasonal."""
    return fit_holt_winters(
        train,
        horizon,
        trend="add",
        damped=True,
        seasonal="add",
        seasonal_periods=SEASONAL_PERIOD_WEEKS,
    )


def forecast_autoreg(train: pd.Series, horizon: int) -> pd.DataFrame:
    """AutoReg with lag order chosen by AIC on the current training window.

    An intercept is included. If AIC selects no lag, lag 1 is used so the
    model still has an autoregressive term. Intervals are the model's own
    95% prediction intervals on the log scale, then back-transformed.
    """
    log_cases = _log_series(train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        selection = ar_select_order(log_cases, maxlag=MAX_AR_LAG, ic="aic", trend="c")
        lags = selection.ar_lags if selection.ar_lags else [1]
        fitted = AutoReg(log_cases, lags=lags, trend="c").fit()
        prediction = fitted.get_prediction(start=len(log_cases), end=len(log_cases) + horizon - 1)
        interval = prediction.conf_int(alpha=0.05)
    mean = np.asarray(prediction.predicted_mean)
    return back_transform_forecast(
        mean,
        interval.iloc[:, 0].to_numpy(),
        interval.iloc[:, 1].to_numpy(),
        future_week_index(train, horizon),
    )


# Display names are the labels written to results/*.csv. Keep this order:
# evaluation summarises models in registry order.
MODELS = {
    "Naive (last week)": forecast_naive,
    "Holt-Winters (level)": forecast_hw_level,
    "Holt-Winters (damped trend)": forecast_hw_damped,
    "Holt-Winters (damped trend + annual season)": forecast_hw_seasonal,
    "AutoReg (AIC lag)": forecast_autoreg,
}
