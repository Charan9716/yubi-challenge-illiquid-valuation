"""End-to-end CLI, CSV ingestion, stress-shock, and Kalman anchor tests."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from yubi_valuation.benchmark import run_benchmark
from yubi_valuation.cli import main
from yubi_valuation.pipeline import IlliquidValuationEngine
from yubi_valuation.simulator import simulate_fixed_income_market
from yubi_valuation.types import BondSpec, DayCountConvention, Seniority


class TestStressAndCLI(unittest.TestCase):
    def test_kalman_anchor_blending_decay(self) -> None:
        market = simulate_fixed_income_market(n_train=300, n_test=20, seed=7)
        engine = IlliquidValuationEngine(curve=market.curve).fit(
            market.train_observations, market.valuation_date, seed=7
        )
        bond = market.test_bonds[0]
        cross_res = engine.value_bond(bond, market.valuation_date, days_since_last_trade=90.0)
        # Live print 40 bps tighter than cross-sectional prior
        live_anchor = max(15.0, cross_res.point_spread_bps - 40.0)

        fresh_res = engine.value_bond(
            bond,
            market.valuation_date,
            days_since_last_trade=0.5,
            last_observed_spread_bps=live_anchor,
        )
        stale_res = engine.value_bond(
            bond,
            market.valuation_date,
            days_since_last_trade=180.0,
            last_observed_spread_bps=live_anchor,
        )
        # Fresh quote anchors closely to live_anchor; stale quote reverts toward cross-section
        self.assertLess(abs(fresh_res.point_spread_bps - live_anchor), 15.0)
        self.assertGreater(
            abs(stale_res.point_spread_bps - live_anchor),
            abs(fresh_res.point_spread_bps - live_anchor),
        )
        self.assertLess(fresh_res.spread_std_bps, stale_res.spread_std_bps)

    def test_credit_crisis_shock_stability(self) -> None:
        report = run_benchmark(n_bonds=320, seed=11, spread_shock_mult=2.5)
        self.assertGreater(report.throughput_bonds_per_sec, 100.0)
        self.assertGreaterEqual(report.calibration.coverage_by_level[0.90], 0.80)
        self.assertLess(report.calibration.miscalibration_ece, 0.10)

    def test_bond_spec_validation_guards(self) -> None:
        with self.assertRaises(ValueError):
            BondSpec(
                bond_id="BAD_RATING",
                issuer="X",
                sector="Energy",
                rating="ZZZ",
                seniority=Seniority.SENIOR_UNSECURED,
                coupon_rate=0.05,
                frequency=2,
                day_count=DayCountConvention.ACT_365,
                issue_date=date(2024, 1, 1),
                maturity_date=date(2029, 1, 1),
            )
        with self.assertRaises(ValueError):
            BondSpec(
                bond_id="BAD_CALL",
                issuer="X",
                sector="Energy",
                rating="BBB",
                seniority=Seniority.SENIOR_UNSECURED,
                coupon_rate=0.05,
                frequency=2,
                day_count=DayCountConvention.ACT_365,
                issue_date=date(2024, 1, 1),
                maturity_date=date(2029, 1, 1),
                is_callable=True,
            )

    def test_cli_run_and_score_csv_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_run = tmp / "run_report.json"
            rc1 = main(["run", "--n-bonds", "200", "--seed", "42", "--output-json", str(out_run)])
            self.assertEqual(rc1, 0)
            data_run = json.loads(out_run.read_text(encoding="utf-8"))
            self.assertIn("calibration", data_run)
            self.assertEqual(data_run["n_train"] + data_run["n_test"], 200)

            csv_path = tmp / "obs.csv"
            market = simulate_fixed_income_market(n_train=40, n_test=5, seed=5)
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "bond_id",
                        "issuer",
                        "sector",
                        "rating",
                        "seniority",
                        "coupon_rate",
                        "frequency",
                        "day_count",
                        "issue_date",
                        "maturity_date",
                        "face_value",
                        "issue_size_mm",
                        "quote_date",
                        "observed_spread_bps",
                        "bid_ask_bps",
                        "quote_quality",
                        "days_since_trade",
                    ],
                )
                writer.writeheader()
                for obs in market.train_observations:
                    b = obs.bond
                    writer.writerow(
                        {
                            "bond_id": b.bond_id,
                            "issuer": b.issuer,
                            "sector": b.sector,
                            "rating": b.rating,
                            "seniority": b.seniority.value,
                            "coupon_rate": b.coupon_rate,
                            "frequency": b.frequency,
                            "day_count": b.day_count.value,
                            "issue_date": b.issue_date.isoformat(),
                            "maturity_date": b.maturity_date.isoformat(),
                            "face_value": b.face_value,
                            "issue_size_mm": b.issue_size_mm,
                            "quote_date": obs.quote_date.isoformat(),
                            "observed_spread_bps": obs.observed_spread_bps,
                            "bid_ask_bps": obs.bid_ask_bps,
                            "quote_quality": obs.quote_quality,
                            "days_since_trade": obs.days_since_trade,
                        }
                    )

            out_csv = tmp / "scored.json"
            rc2 = main(
                [
                    "score-csv",
                    "--input-csv",
                    str(csv_path),
                    "--val-date",
                    (market.valuation_date + timedelta(days=1)).isoformat(),
                    "--output-json",
                    str(out_csv),
                ]
            )
            self.assertEqual(rc2, 0)
            scored = json.loads(out_csv.read_text(encoding="utf-8"))
            self.assertEqual(len(scored), 40)
            self.assertIn("ci90_price", scored[0])


if __name__ == "__main__":
    unittest.main()
