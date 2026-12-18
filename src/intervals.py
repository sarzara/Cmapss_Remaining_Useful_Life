"""Split conformal (Lei et al., 2018) and Mondrian conformal (Vovk et al., 2005) intervals."""
import numpy as np

from src import config


def conformal_threshold(scores, p):
    """The ceil((n + 1) p)-th smallest score (Lei et al., 2018). scores must hold one value per
    exchangeable unit, here one per calibration engine, so n is the number of engines."""
    n = len(scores)
    k = int(np.ceil((n + 1) * p))
    if k > n:
        return np.inf
    return np.sort(scores)[k - 1]


def split_conformal(cal_y, cal_pred, test_pred, p):
    """Interval test_pred ± q, with q from the absolute residuals of the calibration engines."""
    q = conformal_threshold(np.abs(cal_y - cal_pred), p)
    return test_pred - q, test_pred + q


def mondrian_groups(pred):
    """Group index by predicted RUL: 0 below 50, 1 from 50 to 100, 2 at 100 or more cycles."""
    return np.digitize(pred, config.MONDRIAN_LIMITS[1:-1])


def mondrian_own_group(cal_pred, cal_engine, test_pred):
    """True where a target sample's predicted-RUL group has at least MONDRIAN_MIN_ENGINES
    calibration engines, i.e. where Mondrian uses the group's own threshold."""
    g_cal, g_test = mondrian_groups(cal_pred), mondrian_groups(test_pred)
    own = [g for g in np.unique(g_cal)
           if len(np.unique(cal_engine[g_cal == g])) >= config.MONDRIAN_MIN_ENGINES]
    return np.isin(g_test, own)


def mondrian_conformal(cal_y, cal_pred, cal_engine, test_pred, p):
    """Separate thresholds per predicted-RUL group (one sample per calibration engine). A group with
    fewer than MONDRIAN_MIN_ENGINES calibration engines uses the pooled threshold."""
    assert len(np.unique(cal_engine)) == len(cal_engine), "one calibration sample per engine"
    scores = np.abs(cal_y - cal_pred)
    g_cal, g_test = mondrian_groups(cal_pred), mondrian_groups(test_pred)
    q = np.full(len(test_pred), conformal_threshold(scores, p))
    own = mondrian_own_group(cal_pred, cal_engine, test_pred)
    for g in np.unique(g_test[own]):
        q[g_test == g] = conformal_threshold(scores[g_cal == g], p)
    return test_pred - q, test_pred + q
