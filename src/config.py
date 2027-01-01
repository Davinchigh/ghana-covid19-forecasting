"""Shared paths and analysis constants for the Ghana COVID-19 pipeline.

These values are part of the published result. Changing the horizon, the first
training window, or the wave cutoff would change the tables in results/.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
DAILY_DATA_PATH = DATA_DIR / "who_ghana_daily.csv"

# 4 weeks = 28 days, the forecast horizon used throughout the project.
FORECAST_HORIZON_WEEKS = 4
# Two years of weekly data: long enough for the annual seasonal models to start.
INITIAL_TRAIN_WEEKS = 104
# Folds whose first test week falls on or before this date are the wave period.
WAVE_PERIOD_END = pd.Timestamp("2022-12-31")
WEEKLY_FREQUENCY = "W-SUN"
SEASONAL_PERIOD_WEEKS = 52
AUTOREG_MODEL_NAME = "AutoReg (AIC lag)"
