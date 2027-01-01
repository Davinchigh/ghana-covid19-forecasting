"""Rolling-origin split helper.

The split logic now lives in evaluation.py. This module re-exports it so
older imports keep working.
"""
from .evaluation import rolling_origin_splits

__all__ = ["rolling_origin_splits"]
