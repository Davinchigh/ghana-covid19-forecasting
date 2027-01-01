"""Rolling-origin cross-validation and the model comparison table.

Training windows expand from an initial 104 weeks. Each fold forecasts the
next 4 weeks from data available at that origin, so later weeks never leak
into the fit. Only complete 4-week test windows are kept.
"""
from __future__ import annotations

import pandas as pd

from .config import FORECAST_HORIZON_WEEKS, INITIAL_TRAIN_WEEKS, WAVE_PERIOD_END
from .metrics import mae, mape, rmse
from .models import MODELS


def rolling_origin_splits(
    n_weeks: int, initial: int, horizon: int, step: int | None = None
) -> list[tuple[int, int]]:
    """Return (train_end, test_end) index pairs for expanding-window folds.

    Training uses positions [0, train_end); the test window is [train_end, test_end).
    The origin advances by `step` weeks (default: `horizon`) and incomplete
    trailing windows are dropped.
    """
    step = horizon if step is None else step
    if initial < 1 or horizon < 1 or step < 1:
        raise ValueError("initial, horizon and step must be positive")
    splits = []
    train_end = initial
    while train_end + horizon <= n_weeks:
        splits.append((train_end, train_end + horizon))
        train_end += step
    return splits


def run_rolling_origin_cv(
    weekly: pd.Series,
    initial: int = INITIAL_TRAIN_WEEKS,
    horizon: int = FORECAST_HORIZON_WEEKS,
) -> pd.DataFrame:
    """Forecast every model at every rolling origin and collect the test weeks.

    A failed fit is printed and skipped rather than aborting the whole run,
    so one unstable fold does not hide the rest of the comparison. On the
    current Ghana series every fold succeeds.
    """
    rows = []
    splits = rolling_origin_splits(len(weekly), initial, horizon)
    for name, forecast_fn in MODELS.items():
        for fold, (train_end, test_end) in enumerate(splits):
            train = weekly.iloc[:train_end]
            test = weekly.iloc[train_end:test_end]
            try:
                forecast = forecast_fn(train, horizon)
            except Exception as exc:  # a failed fit is reported, not hidden
                print(f"  warning: {name} fold {fold} failed: {exc}")
                continue
            for (week, actual), (_, row) in zip(test.items(), forecast.iterrows()):
                rows.append(
                    {
                        "model": name,
                        "fold": fold,
                        "week_ending": week,
                        "actual": actual,
                        "mean": row["mean"],
                        "lo": row["lo"],
                        "hi": row["hi"],
                    }
                )
    return pd.DataFrame(rows)


def summarise_cv_metrics(cv_forecasts: pd.DataFrame) -> pd.DataFrame:
    """MAE, RMSE, MAPE and 95% interval coverage for each model and period.

    Three scopes are reported: all folds, the wave period (first test week on
    or before 31 December 2022), and the post-wave period. Overall errors are
    dominated by the large 2020-2022 waves, so the split shows how the models
    behave once weekly counts are near zero.
    """
    rows = []
    for name, model_rows in cv_forecasts.groupby("model", sort=False):
        fold_start = model_rows.groupby("fold")["week_ending"].transform("min")
        scopes = {
            "all": model_rows,
            "wave (to 2022-12)": model_rows[fold_start <= WAVE_PERIOD_END],
            "post-wave (2023+)": model_rows[fold_start > WAVE_PERIOD_END],
        }
        for scope, scope_rows in scopes.items():
            if scope_rows.empty:
                continue
            inside = (scope_rows["actual"] >= scope_rows["lo"]) & (
                scope_rows["actual"] <= scope_rows["hi"]
            )
            rows.append(
                {
                    "model": name,
                    "scope": scope,
                    "n_folds": scope_rows["fold"].nunique(),
                    "n_points": len(scope_rows),
                    "MAE": mae(scope_rows["actual"], scope_rows["mean"]),
                    "RMSE": rmse(scope_rows["actual"], scope_rows["mean"]),
                    "MAPE_nonzero_pct": mape(scope_rows["actual"], scope_rows["mean"]),
                    "PI95_coverage_pct": float(inside.mean() * 100),
                }
            )
    return pd.DataFrame(rows)
