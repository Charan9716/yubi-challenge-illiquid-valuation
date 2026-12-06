"""Statistical calibration invariants, monotonicity, and adversarial stress tests."""

from __future__ import annotations

import math
import unittest
from datetime import date

from yubi_valuation.calibration import evaluate_calibration
from yubi_valuation.pipeline import IlliquidValuationEngine
from yubi_valuation.simulator import simulate_fixed_income_market
from yubi_valuation.types import BondSpec, DayCountConvention, Seniority


class TestCalibrationAndAdversarialInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.market = simulate_fixed_income_market(n_train=600, n_test=250, seed=42)
        cls.engine = IlliquidValuationEngine(curve=cls.market.curve).fit(
            cls.market.train_observations,
            cls.market.valuation_date,
            cal_fraction=0.25,
            seed=42,
        )
        cls.results = cls.engine.value_portfolio(
            [(b, age, None) for b, age in zip(cls.market.test_bonds, cls.market.test_days_since_trade)],
            cls.market.valuation_date,
        )

    def test_nested_interval_coherence_and_positivity(self) -> None:
        levels = (0.50, 0.80, 0.90, 0.95)
        for res in self.results:
            self.assertTrue(math.isfinite(res.point_spread_bps))
            self.assertTrue(math.isfinite(res.dirty_price))
            self.assertGreater(res.point_spread_bps, 0.0)
            self.assertGreater(res.dirty_price, 0.0)
            self.assertLessEqual(res.clean_price, res.dirty_price + 1e-9)

            prev_sw = -1.0
            prev_pw = -1.0
            for lvl in levels:
                iv = res.interval(lvl)
                self.assertGreater(iv.spread_lower_bps, 0.0)
                self.assertGreater(iv.price_lower, 0.0)
                self.assertLessEqual(iv.spread_lower_bps, res.point_spread_bps + 1e-6)
                self.assertGreaterEqual(iv.spread_upper_bps, res.point_spread_bps - 1e-6)
                self.assertLessEqual(iv.price_lower, res.dirty_price + 1e-6)
                self.assertGreaterEqual(iv.price_upper, res.dirty_price - 1e-6)

                sw = iv.spread_upper_bps - iv.spread_lower_bps
                pw = iv.price_upper - iv.price_lower
                self.assertGreaterEqual(sw, prev_sw - 1e-9)
                self.assertGreaterEqual(pw, prev_pw - 1e-9)
                prev_sw = sw
                prev_pw = pw

    def test_out_of_sample_conformal_coverage(self) -> None:
        metrics = evaluate_calibration(
            true_spreads_bps=self.market.test_true_spreads_bps,
            true_prices=self.market.test_true_prices,
            results=self.results,
        )
        # Finite-sample conformal guarantee within binomial tolerance for N=250
        for lvl, emp_cov in metrics.coverage_by_level.items():
            self.assertGreaterEqual(
                emp_cov,
                lvl - 0.08,
                f"Under-coverage at {lvl:.0%}: got {emp_cov:.2%}",
            )
        self.assertLess(metrics.miscalibration_ece, 0.08)

    def test_monotonic_uncertainty_with_staleness(self) -> None:
        probe_bond = self.market.test_bonds[0]
        ages = [0.0, 10.0, 45.0, 180.0, 365.0]
        spread_stds = []
        widths_90 = []
        for age in ages:
            res = self.engine.value_bond(probe_bond, self.market.valuation_date, days_since_last_trade=age)
            spread_stds.append(res.spread_std_bps)
            iv90 = res.interval(0.90)
            widths_90.append(iv90.spread_upper_bps - iv90.spread_lower_bps)

        for i in range(len(ages) - 1):
            self.assertLess(spread_stds[i], spread_stds[i + 1])
            self.assertLessEqual(widths_90[i], widths_90[i + 1])

    def test_epistemic_uncertainty_higher_for_unseen_dark_bond(self) -> None:
        # In-distribution liquid bond
        in_dist = BondSpec(
            bond_id="IN_DIST",
            issuer="ISSUER_000",
            sector="Financials",
            rating="A",
            seniority=Seniority.SENIOR_UNSECURED,
            coupon_rate=0.07,
            frequency=2,
            day_count=DayCountConvention.ACT_365,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2030, 1, 1),
            issue_size_mm=500.0,
        )
        # Out-of-distribution unseen sector + extreme maturity + CCC + small size
        unseen_dark = BondSpec(
            bond_id="UNSEEN_DARK",
            issuer="BRAND_NEW_ISSUER",
            sector="Aerospace_Unseen",
            rating="CCC",
            seniority=Seniority.SUBORDINATED,
            coupon_rate=0.14,
            frequency=1,
            day_count=DayCountConvention.ACT_360,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2052, 1, 1),
            issue_size_mm=15.0,
        )
        res_in = self.engine.value_bond(in_dist, self.market.valuation_date, days_since_last_trade=5.0)
        res_dark = self.engine.value_bond(unseen_dark, self.market.valuation_date, days_since_last_trade=120.0)

        self.assertGreater(res_dark.epistemic_std_bps, res_in.epistemic_std_bps)
        self.assertGreater(res_dark.spread_std_bps, res_in.spread_std_bps)
        self.assertLess(res_dark.effective_sample_size, res_in.effective_sample_size)

    def test_adversarial_outlier_contamination_resilience(self) -> None:
        # 15% severely corrupted dealer prints in training data
        dirty_market = simulate_fixed_income_market(
            n_train=400, n_test=120, seed=99, outlier_rate=0.15
        )
        robust_engine = IlliquidValuationEngine(curve=dirty_market.curve).fit(
            dirty_market.train_observations, dirty_market.valuation_date, seed=99
        )
        res_list = robust_engine.value_portfolio(
            [(b, age, None) for b, age in zip(dirty_market.test_bonds, dirty_market.test_days_since_trade)],
            dirty_market.valuation_date,
        )
        metrics = evaluate_calibration(
            dirty_market.test_true_spreads_bps, dirty_market.test_true_prices, res_list
        )
        self.assertLess(metrics.price_mae, 4.5)
        self.assertGreaterEqual(metrics.coverage_by_level[0.90], 0.80)


if __name__ == "__main__":
    unittest.main()
