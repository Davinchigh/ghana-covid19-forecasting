"""Light checks that each forecaster returns a usable 4-week table."""
import numpy as np
import pandas as pd
import pytest

from src.models import MODELS, future_week_index


def _weekly_series(n_weeks: int = 120) -> pd.Series:
    """A synthetic weekly series long enough for the annual seasonal model."""
    index = pd.date_range("2020-01-05", periods=n_weeks, freq="W-SUN")
    seasonal = 20 + 8 * np.sin(np.arange(n_weeks) * 2 * np.pi / 52)
    values = np.clip(seasonal, 0, None)
    series = pd.Series(values, index=index, name="weekly_cases")
    series.index.name = "week_ending"
    return series


@pytest.mark.parametrize("model_name", list(MODELS))
def test_each_model_returns_horizon_interval_in_case_counts(model_name):
    """Each model returns four non-negative weeks with lo <= mean <= hi."""
    weekly = _weekly_series()
    horizon = 4
    forecast = MODELS[model_name](weekly, horizon)
    assert list(forecast.columns) == ["mean", "lo", "hi"]
    assert len(forecast) == horizon
    assert list(forecast.index) == list(future_week_index(weekly, horizon))
    assert (forecast["mean"] >= 0).all()
    assert (forecast["lo"] >= 0).all()
    assert (forecast["lo"] <= forecast["mean"]).all()
    assert (forecast["mean"] <= forecast["hi"]).all()
