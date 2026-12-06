"""Invariants for Nelson-Siegel-Svensson sovereign yield curve calibration."""

from __future__ import annotations

import unittest

import numpy as np

from yubi_valuation.yield_curve import SovereignYieldCurve


class TestYieldCurveInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.tenors = [0.25, 0.5, 1.0, 2.0, 5.0, 7.0, 10.0, 20.0, 30.0]
        self.yields = [0.055, 0.057, 0.059, 0.061, 0.063, 0.064, 0.065, 0.066, 0.0665]
        self.curve = SovereignYieldCurve.fit(self.tenors, self.yields)

    def test_discount_factor_boundary_and_monotonicity(self) -> None:
        self.assertAlmostEqual(self.curve.discount_factor(0.0), 1.0, places=9)
        grid = np.linspace(0.05, 30.0, 200)
        dfs = self.curve.discount_factor(grid)
        self.assertTrue(np.all(dfs > 0.0))
        self.assertTrue(np.all(dfs <= 1.0))
        self.assertTrue(np.all(np.diff(dfs) < 0.0))

    def test_positive_forward_rates(self) -> None:
        grid = np.linspace(0.1, 29.0, 60)
        for t in grid:
            fwd = self.curve.forward_rate(float(t), float(t + 0.5))
            self.assertGreater(fwd, 0.0)

    def test_benchmark_fit_accuracy(self) -> None:
        preds = self.curve.zero_rate(np.asarray(self.tenors))
        max_err_bps = float(np.max(np.abs(preds - np.asarray(self.yields))) * 1e4)
        self.assertLess(max_err_bps, 5.0)


if __name__ == "__main__":
    unittest.main()
