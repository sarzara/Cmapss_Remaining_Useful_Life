"""Per-sample metrics. Averaging over engines and seeds is done in statistics.py."""
import numpy as np

from src import config


def abs_error(y, pred):
    """Absolute error of each prediction."""
    return np.abs(y - pred)


def covered(y, lo, hi):
    """1 if the true value lies inside the interval, else 0."""
    return ((y >= lo) & (y <= hi)).astype(float)


def width(lo, hi):
    """Interval width in cycles."""
    return hi - lo


def calibration_error(coverage_by_level):
    """Mean |coverage - nominal| over the levels in config.LEVELS.
    coverage_by_level: dict level -> mean coverage."""
    return float(np.mean([abs(coverage_by_level[p] - p) for p in config.LEVELS]))


def band(y):
    """Remaining-life band index of the true capped RUL."""
    return np.digitize(y, config.RUL_BANDS[1:-1])
