"""Light checks for CV summarising and Holt-Winters model selection."""
import pandas as pd

from src.evaluation import summarise_cv_metrics
from src.forecasting import select_best_holt_winters


def test_summarise_cv_metrics_reports_coverage_and_wave_split():
    """Coverage uses the interval bounds, and folds split at the wave cutoff."""
    cv_forecasts = pd.DataFrame(
        {
            "model": ["Naive (last week)"] * 4,
            "fold": [0, 0, 1, 1],
            "week_ending": pd.to_datetime(
                ["2022-12-18", "2022-12-25", "2023-01-01", "2023-01-08"]
            ),
            "actual": [10.0, 12.0, 0.0, 2.0],
            "mean": [11.0, 11.0, 1.0, 1.0],
            "lo": [8.0, 8.0, 0.0, 0.0],
            "hi": [14.0, 14.0, 3.0, 3.0],
        }
    )
    metrics = summarise_cv_metrics(cv_forecasts)
    overall = metrics[metrics["scope"] == "all"].iloc[0]
    assert overall["n_folds"] == 2
    assert overall["n_points"] == 4
    assert overall["PI95_coverage_pct"] == 100.0
    scopes = set(metrics["scope"])
    assert scopes == {"all", "wave (to 2022-12)", "post-wave (2023+)"}


def test_select_best_holt_winters_uses_overall_rmse():
    """Pick the Holt-Winters name with the lowest overall RMSE, ignoring AutoReg."""
    metrics = pd.DataFrame(
        {
            "model": [
                "Naive (last week)",
                "Holt-Winters (level)",
                "Holt-Winters (damped trend)",
                "Holt-Winters (damped trend + annual season)",
                "AutoReg (AIC lag)",
            ],
            "scope": ["all"] * 5,
            "RMSE": [10.0, 9.0, 50.0, 12.0, 8.0],
        }
    )
    # AutoReg has the lowest RMSE, but selection is among Holt-Winters names only.
    assert select_best_holt_winters(metrics) == "Holt-Winters (level)"
