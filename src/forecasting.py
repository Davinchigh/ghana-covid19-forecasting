"""Final 28-day forecasts on the full weekly series.

Cross-validation scores models on past origins. The published forecast is a
separate refit that uses every observed week. There is no future actual yet,
so these forecasts are not scored here.
"""
from __future__ import annotations

import pandas as pd

from .config import AUTOREG_MODEL_NAME, FORECAST_HORIZON_WEEKS
from .models import MODELS


def select_best_holt_winters(metrics: pd.DataFrame) -> str:
    """Return the Holt-Winters variant with the lowest CV RMSE on all folds.

    RMSE is the selection rule used in the original analysis: it penalises
    the large wave-period misses more than MAE does. AutoReg is always kept
    as the second published model, regardless of this ranking.
    """
    overall = metrics[metrics["scope"] == "all"].set_index("model")
    holt_winters_names = [name for name in overall.index if name.startswith("Holt")]
    return overall.loc[holt_winters_names, "RMSE"].idxmin()


def forecast_final_models(
    weekly: pd.Series,
    best_holt_winters: str,
    horizon: int = FORECAST_HORIZON_WEEKS,
) -> dict[str, pd.DataFrame]:
    """Refit the chosen Holt-Winters variant and AutoReg on the full series.

    The returned dict keeps that order: Holt-Winters first, AutoReg second.
    Reporting and the forecast figure rely on it.
    """
    model_names = (best_holt_winters, AUTOREG_MODEL_NAME)
    return {name: MODELS[name](weekly, horizon) for name in model_names}
