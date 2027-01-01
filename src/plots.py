"""Figures for the weekly Ghana case series, forecasts, and CV errors.

Counts on every axis are weekly totals of new cases reported to WHO.
Plotting does not compute forecasts or metrics; it only draws tables that
earlier stages already produced.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATA_SOURCE_NOTE = "Data: WHO COVID-19 Dashboard (Ghana), aggregated to weekly totals"
COLOURS = {"obs": "#222222", "hw": "#1f6fb2", "ar": "#d1495b", "naive": "#888888"}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 100,
    }
)


def _add_source_note(fig) -> None:
    """Place the WHO attribution along the bottom of the figure."""
    fig.text(0.01, 0.005, DATA_SOURCE_NOTE, fontsize=8, color="#555555", ha="left", va="bottom")


def _save_figure(fig, out: Path, top: float = 1.0) -> None:
    """Tighten the layout, add the source note, write a 150 dpi PNG, and close."""
    fig.tight_layout(rect=(0, 0.03, 1, top))
    _add_source_note(fig)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_series_stl(weekly: pd.Series, stl_result, out: Path) -> None:
    """Weekly cases on top, then STL trend, annual seasonal, and residual."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(weekly.index, weekly.values, color=COLOURS["obs"], lw=1.2)
    axes[0].set_title(
        "Ghana: weekly new COVID-19 cases (top); STL of log(1 + cases), period 52 weeks (below)",
        loc="left",
        fontsize=11,
    )
    axes[0].set_ylabel("Cases per week")
    parts = [
        ("Trend", stl_result.trend),
        ("Seasonal (annual)", stl_result.seasonal),
        ("Residual", stl_result.resid),
    ]
    for axis, (name, values) in zip(axes[1:], parts):
        axis.plot(values.index, values.values, color=COLOURS["hw"], lw=1.1)
        axis.set_ylabel(f"{name}\nlog(1 + cases)")
    axes[-1].set_xlabel("Week ending (Sunday)")
    _save_figure(fig, out)


def plot_forecast(
    weekly: pd.Series,
    final_forecasts: dict,
    cv_forecasts: pd.DataFrame,
    backtest_models: list,
    out: Path,
) -> None:
    """Last 52 weeks with the 28-day forecasts, then the rolling-origin backtest.

    The backtest panel uses a symmetric log scale so the near-zero post-2022
    weeks remain visible next to the earlier waves.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 9))
    history = weekly.iloc[-52:]
    forecast_axis = axes[0]
    forecast_axis.plot(
        history.index, history.values, color=COLOURS["obs"], lw=1.4, label="Actual (last 52 weeks)"
    )
    for name, forecast in final_forecasts.items():
        colour = COLOURS["hw"] if name.startswith("Holt") else COLOURS["ar"]
        forecast_axis.plot(
            forecast.index, forecast["mean"], color=colour, lw=2, marker="o", ms=4, label=f"{name}: forecast"
        )
        forecast_axis.fill_between(
            forecast.index, forecast["lo"], forecast["hi"], color=colour, alpha=0.18, label=f"{name}: 95% PI"
        )
    forecast_axis.set_title("28-day (4-week) forecast with 95% prediction intervals", loc="left", fontsize=11)
    forecast_axis.set_ylabel("Cases per week")
    forecast_axis.set_xlabel("Week ending (Sunday)")
    forecast_axis.legend(fontsize=8, ncol=2)

    backtest_axis = axes[1]
    first = cv_forecasts[cv_forecasts["model"] == backtest_models[0]]
    backtest_axis.plot(first["week_ending"], first["actual"], color=COLOURS["obs"], lw=1.4, label="Actual")
    for model_name in backtest_models:
        model_rows = cv_forecasts[cv_forecasts["model"] == model_name]
        colour = COLOURS["hw"] if model_name.startswith("Holt") else COLOURS["ar"]
        backtest_axis.plot(
            model_rows["week_ending"],
            model_rows["mean"],
            color=colour,
            lw=1,
            label=f"{model_name}: 4-week-ahead forecast",
        )
        backtest_axis.fill_between(
            model_rows["week_ending"], model_rows["lo"], model_rows["hi"], color=colour, alpha=0.15
        )
    backtest_axis.set_yscale("symlog", linthresh=10)
    backtest_axis.set_ylim(bottom=0)
    backtest_axis.set_title(
        "Rolling-origin backtest: each 4-week window forecast from data available at its origin",
        loc="left",
        fontsize=11,
    )
    backtest_axis.set_ylabel("Cases per week (symlog scale)")
    backtest_axis.set_xlabel("Week ending (Sunday)")
    backtest_axis.legend(fontsize=8)
    _save_figure(fig, out)


def plot_cv_errors(metrics: pd.DataFrame, out: Path) -> None:
    """Horizontal bars of overall MAE and RMSE, largest error at the top."""
    overall = metrics[metrics["scope"] == "all"].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for axis, column in zip(axes, ["MAE", "RMSE"]):
        ranked = overall[column].sort_values(ascending=False)
        ranked.plot.barh(ax=axis, color=COLOURS["hw"])
        axis.set_xlabel(f"{column} (cases per week)")
        axis.set_ylabel("")
        axis.set_title(f"Rolling-origin CV {column}", loc="left", fontsize=11)
        axis.grid(axis="y", alpha=0)
        for i, value in enumerate(ranked):
            axis.text(value, i, f" {value:,.0f}", va="center", fontsize=8)
    fig.suptitle(
        "Cross-validation error by model (4-week horizon, all folds; lower is better)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    _save_figure(fig, out, top=0.95)
