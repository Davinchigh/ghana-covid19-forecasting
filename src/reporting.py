"""Write result tables, save figures, and print the short console summary.

This module does not fit models or compute metrics. It only records outputs
that earlier stages have already produced.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import plots
from .config import AUTOREG_MODEL_NAME, FIGURES_DIR, RESULTS_DIR


def ensure_output_dirs(
    results_dir: Path = RESULTS_DIR, figures_dir: Path = FIGURES_DIR
) -> tuple[Path, Path]:
    """Create results/ and figures/ if they are missing."""
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)
    return results_dir, figures_dir


def print_series_summary(daily: pd.DataFrame, weekly: pd.Series) -> None:
    """Print row counts, the weekly date range, total cases, and the zero-week share."""
    print(
        f"Daily rows: {len(daily)}; weekly points: {len(weekly)} "
        f"({weekly.index[0].date()} to {weekly.index[-1].date()}); total cases {weekly.sum():,.0f}"
    )
    print(f"Weeks with zero reported cases: {(weekly == 0).mean() * 100:.1f}%")


def write_stationarity(stationarity: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> None:
    """Save the ADF/KPSS table and print it rounded to four decimal places."""
    stationarity.to_csv(results_dir / "stationarity.csv", index=False, float_format="%.4f")
    print(stationarity.round(4).to_string(index=False))


def write_series_figure(weekly: pd.Series, stl_result, figures_dir: Path = FIGURES_DIR) -> None:
    """Save the weekly series and STL decomposition figure."""
    plots.plot_series_stl(weekly, stl_result, figures_dir / "01_series_stl.png")


def write_cv_outputs(
    cv_forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Save CV forecasts and the metrics table, print the metrics, and draw the error bars."""
    cv_forecasts.to_csv(results_dir / "cv_forecasts.csv", index=False, float_format="%.3f")
    metrics.to_csv(results_dir / "metrics.csv", index=False, float_format="%.3f")
    print(metrics.round(2).to_string(index=False))
    plots.plot_cv_errors(metrics, figures_dir / "03_cv_errors.png")


def write_final_forecasts(
    weekly: pd.Series,
    final_forecasts: dict,
    cv_forecasts: pd.DataFrame,
    best_holt_winters: str,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Save the 28-day forecasts, draw the forecast figure, and print the rounded paths."""
    pd.concat(final_forecasts, names=["model", "week_ending"]).round(1).to_csv(
        results_dir / "final_forecast_28d.csv"
    )
    plots.plot_forecast(
        weekly,
        final_forecasts,
        cv_forecasts,
        [best_holt_winters, AUTOREG_MODEL_NAME],
        figures_dir / "02_forecast.png",
    )
    for name, forecast in final_forecasts.items():
        print(name, "\n", forecast.round(0).to_string())
    print("Done. See results/ and figures/.")
