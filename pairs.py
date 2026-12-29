"""Pairs-trading statistics and signal construction."""

import numpy as np


def _pair(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 3:
        raise ValueError("x and y must be equal-length 1D arrays with at least 3 values")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("inputs must be finite")
    return x, y


def estimate_hedge_ratio(y, x):
    """OLS fit y = intercept + beta*x; returns (intercept, beta)."""
    y, x = _pair(y, x)
    design = np.column_stack([np.ones(len(x)), x])
    intercept, beta = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(intercept), float(beta)


def spread_series(y, x, intercept, beta):
    y, x = _pair(y, x)
    return y - (float(intercept) + float(beta) * x)


def rolling_zscore(values, window=60):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or window < 2 or window > len(values):
        raise ValueError("values must be 1D and 2 <= window <= len(values)")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must be finite")
    out = np.full(len(values), np.nan)
    for i in range(window - 1, len(values)):
        sample = values[i - window + 1:i + 1]
        sd = np.std(sample, ddof=1)
        out[i] = (sample[-1] - np.mean(sample)) / sd if sd > 0 else 0.0
    return out


def mean_reversion_positions(zscore, entry=2.0, exit=0.5):
    """Return spread positions: +1 when spread is cheap, -1 when rich."""
    z = np.asarray(zscore, dtype=float)
    if z.ndim != 1 or not 0 < exit < entry:
        raise ValueError("require 1D zscore and 0 < exit < entry")
    positions = np.zeros(len(z))
    state = 0.0
    for i, value in enumerate(z):
        if not np.isfinite(value):
            positions[i] = 0.0
            state = 0.0
        elif state == 0 and value <= -entry:
            state = 1.0
        elif state == 0 and value >= entry:
            state = -1.0
        elif state == 1 and value >= -exit:
            state = 0.0
        elif state == -1 and value <= exit:
            state = 0.0
        positions[i] = state
    return positions


def adf_regression_statistic(values):
    """Return the t-statistic on lagged level in Δx_t = a + gamma*x_(t-1).

    This is an OLS statistic only; no formal critical values or p-value are
    returned because residual/autocorrelation specifications matter.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 4 or not np.all(np.isfinite(x)):
        raise ValueError("values must be finite 1D data with at least 4 points")
    lagged, delta = x[:-1], np.diff(x)
    design = np.column_stack([np.ones(len(lagged)), lagged])
    coef = np.linalg.lstsq(design, delta, rcond=None)[0]
    residual = delta - design @ coef
    dof = len(delta) - 2
    if dof <= 0:
        raise ValueError("not enough observations")
    variance = residual @ residual / dof
    covariance = variance * np.linalg.inv(design.T @ design)
    se_gamma = np.sqrt(covariance[1, 1])
    return float(coef[1] / se_gamma) if se_gamma > 0 else 0.0
