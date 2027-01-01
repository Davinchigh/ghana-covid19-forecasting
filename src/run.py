"""Single entry point: python -m src.run [--download]

Wires the pipeline stages in order: load, clean, diagnose, cross-validate,
forecast, and report. Analysis lives in the stage modules; this file only
calls them.
"""
from __future__ import annotations

import argparse

from .cleaning import aggregate_daily_to_weekly
from .config import DAILY_DATA_PATH, FORECAST_HORIZON_WEEKS, INITIAL_TRAIN_WEEKS
from .data import load_ghana_daily
from .diagnostics import fit_stl, stationarity_table
from .evaluation import run_rolling_origin_cv, summarise_cv_metrics
from .forecasting import forecast_final_models, select_best_holt_winters
from .reporting import (
    ensure_output_dirs,
    print_series_summary,
    write_cv_outputs,
    write_final_forecasts,
    write_series_figure,
    write_stationarity,
)


def parse_args(argv=None):
    """Parse the optional --download flag."""
    parser = argparse.ArgumentParser(description="Forecast COVID-19 cases in Ghana (WHO data).")
    parser.add_argument(
        "--download",
        action="store_true",
        help="refresh data/who_ghana_daily.csv from WHO first",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Run the full forecasting pipeline and write results/ and figures/."""
    args = parse_args(argv)
    results_dir, figures_dir = ensure_output_dirs()

    if args.download:
        from data.download_who import download

        download()

    daily = load_ghana_daily(DAILY_DATA_PATH)
    weekly = aggregate_daily_to_weekly(daily)
    print_series_summary(daily, weekly)

    stationarity = stationarity_table(weekly)
    write_stationarity(stationarity, results_dir)

    stl_result = fit_stl(weekly)
    write_series_figure(weekly, stl_result, figures_dir)

    print(
        f"Rolling-origin CV: initial={INITIAL_TRAIN_WEEKS} weeks, "
        f"horizon={FORECAST_HORIZON_WEEKS}, expanding window ..."
    )
    cv_forecasts = run_rolling_origin_cv(weekly)
    metrics = summarise_cv_metrics(cv_forecasts)
    write_cv_outputs(cv_forecasts, metrics, results_dir, figures_dir)

    best_holt_winters = select_best_holt_winters(metrics)
    print(f"Best Holt-Winters variant by CV RMSE: {best_holt_winters}")

    final_forecasts = forecast_final_models(weekly, best_holt_winters)
    write_final_forecasts(
        weekly, final_forecasts, cv_forecasts, best_holt_winters, results_dir, figures_dir
    )


if __name__ == "__main__":
    main()
