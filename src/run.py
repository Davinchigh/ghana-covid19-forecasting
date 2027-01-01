"""Single entry point: python -m src.run [--download]

Loads the WHO Ghana data, aggregates to weekly totals, runs stationarity tests and STL,
rolling-origin cross-validation for every model, writes results/ and figures/, and fits
the final 28-day forecasts.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import plots
from .cleaning import aggregate_daily_to_weekly
from .data import DAILY_DATA_PATH, load_ghana_daily
from .diagnostics import fit_stl, stationarity_table
from .evaluation import run_rolling_origin_cv, summarise_cv_metrics
from .models import MODELS

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 4          # weeks = 28 days
INITIAL = 104        # first training window: two years of weekly data
AR_NAME = "AutoReg (AIC lag)"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Forecast COVID-19 cases in Ghana (WHO data).")
    ap.add_argument("--download", action="store_true", help="refresh data/who_ghana_daily.csv from WHO first")
    args = ap.parse_args(argv)
    res_dir, fig_dir = ROOT / "results", ROOT / "figures"
    res_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    if args.download:
        from data.download_who import download
        download()
    daily = load_ghana_daily(DAILY_DATA_PATH)
    weekly = aggregate_daily_to_weekly(daily)
    print(f"Daily rows: {len(daily)}; weekly points: {len(weekly)} "
          f"({weekly.index[0].date()} to {weekly.index[-1].date()}); total cases {weekly.sum():,.0f}")
    print(f"Weeks with zero reported cases: {(weekly == 0).mean() * 100:.1f}%")

    stat = stationarity_table(weekly)
    stat.to_csv(res_dir / "stationarity.csv", index=False, float_format="%.4f")
    print(stat.round(4).to_string(index=False))

    stl_res = fit_stl(weekly)
    plots.plot_series_stl(weekly, stl_res, fig_dir / "01_series_stl.png")

    print(f"Rolling-origin CV: initial={INITIAL} weeks, horizon={HORIZON}, expanding window ...")
    cv = run_rolling_origin_cv(weekly, INITIAL, HORIZON)
    cv.to_csv(res_dir / "cv_forecasts.csv", index=False, float_format="%.3f")
    metrics = summarise_cv_metrics(cv)
    metrics.to_csv(res_dir / "metrics.csv", index=False, float_format="%.3f")
    print(metrics.round(2).to_string(index=False))
    plots.plot_cv_errors(metrics, fig_dir / "03_cv_errors.png")

    allm = metrics[metrics["scope"] == "all"].set_index("model")
    hw_models = [m for m in allm.index if m.startswith("Holt")]
    best_hw = allm.loc[hw_models, "RMSE"].idxmin()
    print(f"Best Holt-Winters variant by CV RMSE: {best_hw}")

    final = {m: MODELS[m](weekly, HORIZON) for m in (best_hw, AR_NAME)}
    pd.concat(final, names=["model", "week_ending"]).round(1).to_csv(res_dir / "final_forecast_28d.csv")
    plots.plot_forecast(weekly, final, cv, [best_hw, AR_NAME], fig_dir / "02_forecast.png")
    for m, f in final.items():
        print(m, "\n", f.round(0).to_string())
    print("Done. See results/ and figures/.")


if __name__ == "__main__":
    main()
