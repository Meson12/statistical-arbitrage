import unittest
import numpy as np
from pairs import estimate_hedge_ratio, spread_series, rolling_zscore, mean_reversion_positions
from backtest import backtest_spread


class PairsTests(unittest.TestCase):
    def test_hedge_ratio(self):
        x = np.arange(10.0)
        y = 3 + 2 * x
        a, b = estimate_hedge_ratio(y, x)
        self.assertAlmostEqual(a, 3)
        self.assertAlmostEqual(b, 2)

    def test_spread(self):
        x = np.arange(5.0)
        np.testing.assert_allclose(spread_series(2 + 3*x, x, 2, 3), 0, atol=1e-10)

    def test_zscore(self):
        z = rolling_zscore(np.arange(10.0), 4)
        self.assertTrue(np.isnan(z[:3]).all())
        self.assertTrue(np.isfinite(z[3:]).all())

    def test_signal_hysteresis(self):
        z = np.array([0, -2.2, -1.0, -0.4, 2.1, 0.2])
        np.testing.assert_array_equal(mean_reversion_positions(z), [0, 1, 1, 0, -1, -1])

    def test_lagged_backtest(self):
        out = backtest_spread([0, .1, .1], [1, 0, 0])
        np.testing.assert_allclose(out["positions"], [0, 1, 0])
        self.assertAlmostEqual(out["returns"][1], .1)


if __name__ == "__main__":
    unittest.main()
