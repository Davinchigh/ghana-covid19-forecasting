"""Load the WHO daily COVID-19 file and keep the Ghana rows.

Cleaning (weekly aggregation, incomplete weeks) lives in cleaning.py so that
file parsing stays separate from the decisions that shape the weekly series.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DAILY_DATA_PATH


def load_ghana_daily(path: str | Path = DAILY_DATA_PATH) -> pd.DataFrame:
    """Read a WHO daily CSV and return Ghana rows sorted by report date.

    The global WHO extract can contain other countries and a UTF-8 BOM, so the
    loader filters on Country_code, parses dates, and drops duplicate days.
    """
    daily = pd.read_csv(path, encoding="utf-8-sig")
    daily = daily[daily["Country_code"].astype(str) == "GH"].copy()
    daily["Date_reported"] = pd.to_datetime(daily["Date_reported"])
    daily = daily.sort_values("Date_reported").drop_duplicates("Date_reported")
    return daily.reset_index(drop=True)
