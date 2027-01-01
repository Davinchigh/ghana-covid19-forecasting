"""Stationarity tests and STL decomposition for the weekly case series.

These checks describe the series. They do not choose which forecasting model
is published. Models are compared later by rolling-origin cross-validation.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss

from .config import SEASONAL_PERIOD_WEEKS


def log1p_cases(weekly: pd.Series) -> pd.Series:
    """Return log(1 + weekly cases), the scale used for tests, STL, and models.

    Counts are right-skewed and include zeros, so the log1p transform is used
    instead of a raw log. Adding 1 keeps zero weeks defined.
    """
    return np.log1p(weekly)


def stationarity_table(weekly: pd.Series) -> pd.DataFrame:
    """ADF and KPSS tests on log(1 + cases) and on its first difference.

    ADF treats a unit root as the null; KPSS treats stationarity as the null.
    Reporting both is useful here because they can disagree on the log level.
    The first difference is included because AutoReg is easier to read on a
    series whose mean does not wander. Warnings from KPSS p-value interpolation
    are silenced; the published p-values are unchanged.
    """
    log_cases = log1p_cases(weekly)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, series in [
            ("log(1+cases)", log_cases),
            ("first difference", log_cases.diff().dropna()),
        ]:
            adf_stat, adf_p = adfuller(series, autolag="AIC")[:2]
            kpss_stat, kpss_p = kpss(series, regression="c", nlags="auto")[:2]
            rows.append(
                {
                    "series": label,
                    "ADF_stat": adf_stat,
                    "ADF_p": adf_p,
                    "KPSS_stat": kpss_stat,
                    "KPSS_p": kpss_p,
                }
            )
    return pd.DataFrame(rows)


def fit_stl(weekly: pd.Series):
    """Robust STL decomposition of log(1 + cases) with a 52-week period.

    Robust fitting limits the pull of the large 2020-2022 waves on the trend
    and seasonal panels. Period 52 matches the annual cycle in weekly data.
    """
    log_cases = log1p_cases(weekly)
    return STL(log_cases, period=SEASONAL_PERIOD_WEEKS, robust=True).fit()
