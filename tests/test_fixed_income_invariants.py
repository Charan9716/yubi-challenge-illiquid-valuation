"""Unit and mathematical invariant tests for fixed-income pricing and analytics."""

from __future__ import annotations

import unittest
from datetime import date

from yubi_valuation.fixed_income import (
    accrued_interest,
    price_bond,
    year_fraction,
    yield_from_dirty_price,
)
from yubi_valuation.types import BondSpec, DayCountConvention, Seniority


class TestFixedIncomeInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.val_date = date(2026, 6, 15)
        self.bullet_bond = BondSpec(
            bond_id="TEST_BULLET",
            issuer="CORP_A",
            sector="Industrials",
            rating="BBB",
            seniority=Seniority.SENIOR_UNSECURED,
            coupon_rate=0.075,
            frequency=2,
            day_count=DayCountConvention.ACT_365,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2031, 1, 15),
            face_value=100.0,
        )
        self.zero_bond = BondSpec(
            bond_id="TEST_ZERO",
            issuer="CORP_A",
            sector="Industrials",
            rating="BBB",
            seniority=Seniority.SENIOR_UNSECURED,
            coupon_rate=0.0,
            frequency=0,
            day_count=DayCountConvention.ACT_365,
            issue_date=date(2024, 6, 15),
            maturity_date=date(2029, 6, 15),
            face_value=100.0,
        )

    def test_day_count_conventions(self) -> None:
        d1 = date(2024, 1, 1)  # leap year
        d2 = date(2025, 1, 1)
        self.assertAlmostEqual(
            year_fraction(d1, d2, DayCountConvention.ACT_ACT), 1.0, places=9
        )
        self.assertAlmostEqual(
            year_fraction(date(2026, 1, 1), date(2026, 7, 1), DayCountConvention.THIRTY_360),
            0.5,
            places=9,
        )
        self.assertAlmostEqual(
            year_fraction(date(2026, 1, 1), date(2026, 12, 31), DayCountConvention.ACT_360),
            364.0 / 360.0,
            places=9,
        )

    def test_ytm_price_roundtrip_parity(self) -> None:
        for freq in (0, 1, 2, 4):
            bond = BondSpec(
                bond_id=f"ROUND_{freq}",
                issuer="CORP_B",
                sector="Financials",
                rating="A",
                seniority=Seniority.SENIOR_UNSECURED,
                coupon_rate=0.0 if freq == 0 else 0.068,
                frequency=freq,
                day_count=DayCountConvention.ACT_365,
                issue_date=date(2024, 3, 1),
                maturity_date=date(2030, 3, 1),
            )
            for y_true in (0.02, 0.065, 0.14, 0.35):
                dirty, clean, acc, *_ = price_bond(bond, self.val_date, y_true)
                self.assertAlmostEqual(clean + acc, dirty, places=9)
                y_rec = yield_from_dirty_price(bond, self.val_date, dirty)
                self.assertAlmostEqual(y_rec, y_true, places=8)

    def test_price_monotonicity_and_strict_convexity(self) -> None:
        y1, y2 = 0.05, 0.11
        y_mid = 0.5 * (y1 + y2)
        p1 = price_bond(self.bullet_bond, self.val_date, y1)[0]
        p2 = price_bond(self.bullet_bond, self.val_date, y2)[0]
        p_mid = price_bond(self.bullet_bond, self.val_date, y_mid)[0]

        self.assertGreater(p1, p2)
        # Strict convexity: P(mid) < 0.5 * (P(y1) + P(y2))
        self.assertLess(p_mid, 0.5 * (p1 + p2))

    def test_dv01_finite_difference_parity(self) -> None:
        y0 = 0.082
        _, _, _, _, _, dv01, _ = price_bond(self.bullet_bond, self.val_date, y0)
        eps = 1e-6  # 0.01 bps
        p_up = price_bond(self.bullet_bond, self.val_date, y0 + eps)[0]
        p_dn = price_bond(self.bullet_bond, self.val_date, y0 - eps)[0]
        fd_dv01 = -(p_up - p_dn) / (2.0 * eps) * 1e-4
        self.assertAlmostEqual(dv01, fd_dv01, places=5)

    def test_accrued_interest_bounds(self) -> None:
        acc = accrued_interest(self.bullet_bond, self.val_date)
        max_cpn = self.bullet_bond.face_value * (
            self.bullet_bond.coupon_rate / self.bullet_bond.frequency
        )
        self.assertGreaterEqual(acc, 0.0)
        self.assertLessEqual(acc, max_cpn)
        self.assertEqual(accrued_interest(self.zero_bond, self.val_date), 0.0)

    def test_callable_price_ceiling_invariant(self) -> None:
        callable_bond = BondSpec(
            bond_id="TEST_CALLABLE",
            issuer="CORP_A",
            sector="Industrials",
            rating="BBB",
            seniority=Seniority.SENIOR_UNSECURED,
            coupon_rate=0.075,
            frequency=2,
            day_count=DayCountConvention.ACT_365,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2031, 1, 15),
            face_value=100.0,
            is_callable=True,
            call_date=date(2028, 1, 15),
            call_price=101.0,
        )
        for y in (0.03, 0.06, 0.09, 0.14):
            p_noncall = price_bond(self.bullet_bond, self.val_date, y)[0]
            p_call = price_bond(callable_bond, self.val_date, y)[0]
            self.assertLessEqual(p_call, p_noncall + 1e-9)


if __name__ == "__main__":
    unittest.main()
