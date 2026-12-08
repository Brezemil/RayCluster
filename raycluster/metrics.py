"""Shared precision/recall/F1, localization error statistics, and batch aggregation metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def compute_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Compute ``(precision, recall, f1)`` from true/false positive and false negative counts."""
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return prec, rec, f1


def compute_error_stats(errors_m: Sequence[float]) -> tuple[float, float, float]:
    """Return ``(mean_error_m, median_error_m, rmse_error_m)`` in meters (NaNs when empty)."""
    if not errors_m:
        return math.nan, math.nan, math.nan
    arr = np.asarray(errors_m, dtype=np.float64)
    mean_v = float(np.mean(arr))
    med_v = float(np.median(arr))
    rmse_v = float(np.sqrt(np.mean(arr * arr)))
    return mean_v, med_v, rmse_v


def mean_and_sample_std(vals: Sequence[float]) -> tuple[float, float]:
    """Compute finite sample mean and Bessel-corrected standard deviation (``ddof=1``)."""
    clean = [float(v) for v in vals if math.isfinite(v)]
    if not clean:
        return 0.0, 0.0
    mean_v = float(np.mean(clean))
    std_v = float(np.std(clean, ddof=1)) if len(clean) >= 2 else 0.0
    return mean_v, std_v
