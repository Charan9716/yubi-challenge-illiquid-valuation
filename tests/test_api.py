"""Tests for the Vercel Python serverless API handlers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.index import handle_benchmark, handle_health, handle_value


class TestVercelAPI(unittest.TestCase):
    def test_health_endpoint(self) -> None:
        res = handle_health()
        self.assertEqual(res["status"], "ok")
        self.assertIn("10Y", res["sovereign_curve_pct"])

    def test_value_endpoint(self) -> None:
        res = handle_value(
            {
                "rating": "BBB",
                "sector": "NBFC",
                "seniority": "SENIOR_UNSECURED",
                "tenor_years": 5.0,
                "coupon_pct": 8.25,
                "frequency": 2,
                "day_count": "ACT/365",
                "issue_size_mm": 120.0,
                "days_since_last_trade": 45.0,
                "is_callable": False,
            }
        )
        self.assertGreater(res["dirty_price"], 0.0)
        self.assertGreater(res["point_spread_bps"], 0.0)
        self.assertIn("90", res["intervals"])
        iv90 = res["intervals"]["90"]
        self.assertLessEqual(iv90["price_lower"], res["dirty_price"])
        self.assertGreaterEqual(iv90["price_upper"], res["dirty_price"])

    def test_benchmark_endpoint(self) -> None:
        res = handle_benchmark({"n_bonds": ["200"], "shock": ["1.0"], "seed": ["42"]})
        self.assertEqual(res["n_train"] + res["n_test"], 200)
        self.assertIn("calibration", res)
        self.assertIn("sovereign_curve_pct", res)


if __name__ == "__main__":
    unittest.main()
