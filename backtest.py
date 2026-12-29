"""Simple pairs spread backtest with lagged signals and proportional costs."""

import numpy as np


def backtest_spread(spread_returns, signals, transaction_cost_bps=0.0):
    """Backtest a unit-notional spread position.

    signals[t] is known at t and applied to return[t+1]. Cost is charged on
    changes in position. Returns represent the return of the long-spread leg.
    """
    r, s = np.asarray(spread_returns, float), np.asarray(signals, float)
    if r.ndim != 1 or s.ndim != 1 or len(r) != len(s) or len(r) == 0:
        raise ValueError("returns and signals must be equal non-empty 1D arrays")
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(s)):
        raise ValueError("inputs must be finite")
    if np.any(np.abs(s) > 1) or transaction_cost_bps < 0:
        raise ValueError("signals must be in [-1,1] and costs non-negative")
    position = np.zeros(len(s))
    position[1:] = s[:-1]
    turnover = np.abs(np.diff(position, prepend=0.0))
    costs = turnover * transaction_cost_bps / 10_000.0
    strategy_returns = position * r - costs
    equity = np.cumprod(1.0 + strategy_returns)
    return {"positions": position, "turnover": turnover, "costs": costs,
            "returns": strategy_returns, "equity": equity}
