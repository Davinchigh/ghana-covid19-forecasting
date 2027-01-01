"""Forecast accuracy metrics, in cases per week unless noted."""
from __future__ import annotations

import numpy as np


def mae(actual, predicted) -> float:
    """Mean absolute error between observed and predicted weekly cases."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual, predicted) -> float:
    """Root mean squared error; large misses (the wave peaks) weigh more than in MAE."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mape(actual, predicted) -> float:
    """Mean absolute percentage error, in percent, using non-zero actuals only.

    Percentage error is undefined when the actual count is zero, and this
    series has many zero weeks after 2022. Those weeks are skipped. If every
    actual is zero, MAPE is returned as NaN.
    """
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    nonzero = actual != 0
    if not nonzero.any():
        return float("nan")
    return float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100.0)
