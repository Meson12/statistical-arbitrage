"""Synthetic cointegrated-pair demonstration; no downloaded data required."""

import numpy as np
from pairs import estimate_hedge_ratio, spread_series, rolling_zscore, mean_reversion_positions
from backtest import backtest_spread


def main():
    rng = np.random.default_rng(7)
    x = 100 + np.cumsum(rng.normal(0, 1, 800))
    stationary_noise = np.zeros(800)
    for i in range(1, 800):
        stationary_noise[i] = 0.85 * stationary_noise[i - 1] + rng.normal(0, 0.8)
    y = 5 + 1.4 * x + stationary_noise

    intercept, beta = estimate_hedge_ratio(y[:500], x[:500])
    spread = spread_series(y, x, intercept, beta)
    z = rolling_zscore(spread, window=40)
    signal = mean_reversion_positions(z)
    # Illustrative spread price changes, scaled to avoid implying real asset returns.
    spread_returns = np.r_[0.0, np.diff(spread) / 100.0]
    result = backtest_spread(spread_returns, signal, transaction_cost_bps=2)
    print(f"Training hedge ratio: {beta:.4f}")
    print(f"Final illustrative equity: {result['equity'][-1]:.4f}")
    print(f"Trades/position changes: {np.count_nonzero(result['turnover']):d}")


if __name__ == "__main__":
    main()
