"""Turn daily WHO reports into the weekly case series used by every later stage.

WHO moved to a weekly reporting rhythm after the early pandemic: most days are
blank and cases arrive in a lump. Daily values therefore mix true zeros with
"no report". Weekly totals remove that artefact.
"""
from __future__ import annotations

import pandas as pd

from .config import WEEKLY_FREQUENCY


def aggregate_daily_to_weekly(daily: pd.DataFrame) -> pd.Series:
    """Sum daily new cases to weeks ending Sunday.

    Blank New_cases days count as zero so the cumulative total is preserved.
    Negative daily values would be reporting revisions; they are clipped at
    zero (none appear in the current Ghana file). A trailing week that does
    not end on Sunday is dropped so every point is a complete week.
    """
    daily_cases = daily.set_index("Date_reported")["New_cases"].astype(float).fillna(0.0)
    daily_cases = daily_cases.clip(lower=0.0)
    weekly = daily_cases.resample(WEEKLY_FREQUENCY).sum()
    last_day = daily_cases.index.max()
    if last_day.dayofweek != 6:  # Monday=0 ... Sunday=6
        weekly = weekly.iloc[:-1]
    weekly.name = "weekly_cases"
    weekly.index.name = "week_ending"
    return weekly
