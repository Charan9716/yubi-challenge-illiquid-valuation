"""Command-line interface for Illiquid Asset Valuation & Uncertainty Calibration."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path
from typing import List, Optional, Sequence

from .benchmark import BenchmarkReport, run_benchmark
from .pipeline import IlliquidValuationEngine
from .types import BondSpec, DayCountConvention, MarketObservation, Seniority
from .yield_curve import SovereignYieldCurve


def _print_report(report: BenchmarkReport) -> None:
    c = report.calibration
    print("=" * 72)
    print("Yubi Illiquid Asset Valuation & Conformal Uncertainty Engine")
    print("=" * 72)
    print(f"Environment   : Python {report.environment['python']} | NumPy {report.environment['numpy']}")
    print(f"Dataset Split : {report.n_train} market observations | {report.n_test} out-of-sample bonds")
    print(
        f"Performance   : fit={report.fit_time_ms:.2f} ms | "
        f"infer_total={report.total_inference_time_ms:.2f} ms | "
        f"throughput={report.throughput_bonds_per_sec:.1f} bonds/s"
    )
    print(
        f"Latency       : p50={report.latency_p50_ms:.3f} ms | "
        f"p95={report.latency_p95_ms:.3f} ms | "
        f"p99={report.latency_p99_ms:.3f} ms"
    )
    print("-" * 72)
    print(
        f"Point Accuracy: Spread MAE={c.spread_mae_bps:.2f} bps (RMSE={c.spread_rmse_bps:.2f} bps) | "
        f"Price MAE={c.price_mae:.3f} (RMSE={c.price_rmse:.3f})"
    )
    print(
        f"Prob Metrics  : Winkler@90={c.winkler_score_90:.3f} | "
        f"CRPS(log-s)={c.crps_log_spread:.4f} | "
        f"ECE={c.miscalibration_ece:.4f} | PIT KS p={c.pit_ks_pvalue:.3f}"
    )
    print("Conformal Empirical Coverage vs Nominal:")
    for lvl in sorted(c.coverage_by_level):
        cov = c.coverage_by_level[lvl]
        width = c.avg_price_width_by_level[lvl]
        print(f"  - {int(lvl * 100):2d}% Nominal -> {cov * 100:5.2f}% Empirical | Avg Price Width = {width:.3f}")
    print("90% Coverage by Liquidity Regime:")
    for tier, cov in sorted(c.coverage_by_tier_90.items()):
        print(f"  - {tier:<12s}: {cov * 100:5.2f}%")
    print("-" * 72)
    print("Sample Valuations (Out-of-Sample):")
    for s in report.sample_valuations:
        print(
            f"  {s['bond_id']} [{s['tier']:<11s} | age={s['days_stale']:>5.1f}d | N_eff={s['n_eff']:>4.1f}] "
            f"Spread={s['point_spread_bps']:>6.1f} bps (true {s['true_spread_bps']:>6.1f}) | "
            f"Price={s['dirty_price']:>7.3f} (true {s['true_price']:>7.3f}) | "
            f"90% CI={s['ci90_price']}"
        )
    print("=" * 72)


def _load_csv_universe(csv_path: Path) -> List[MarketObservation]:
    """Load external bond observations from CSV for ad-hoc valuation runs."""
    obs_list: List[MarketObservation] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bond = BondSpec(
                bond_id=row["bond_id"],
                issuer=row["issuer"],
                sector=row["sector"],
                rating=row["rating"],
                seniority=Seniority(row["seniority"]),
                coupon_rate=float(row["coupon_rate"]),
                frequency=int(row["frequency"]),
                day_count=DayCountConvention(row["day_count"]),
                issue_date=date.fromisoformat(row["issue_date"]),
                maturity_date=date.fromisoformat(row["maturity_date"]),
                face_value=float(row.get("face_value", 100.0)),
                issue_size_mm=float(row.get("issue_size_mm", 250.0)),
                is_callable=row.get("is_callable", "false").lower() == "true",
                call_date=date.fromisoformat(row["call_date"]) if row.get("call_date") else None,
                call_price=float(row["call_price"]) if row.get("call_price") else None,
            )
            obs_list.append(
                MarketObservation(
                    bond=bond,
                    quote_date=date.fromisoformat(row["quote_date"]),
                    observed_spread_bps=float(row["observed_spread_bps"]),
                    bid_ask_bps=float(row.get("bid_ask_bps", 15.0)),
                    quote_quality=float(row.get("quote_quality", 1.0)),
                    days_since_trade=float(row.get("days_since_trade", 0.0)),
                )
            )
    return obs_list


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yubi-val",
        description="Illiquid Asset Valuation & Uncertainty Calibration Engine",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    p_run = sub.add_parser("run", help="Run end-to-end valuation and calibration pipeline")
    p_run.add_argument("--n-bonds", type=int, default=1000, help="Total simulated bonds")
    p_run.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_run.add_argument("--output-json", type=Path, default=None, help="Optional JSON report path")

    p_bench = sub.add_parser("benchmark", help="Run stress & performance benchmark")
    p_bench.add_argument("--n-bonds", type=int, default=1000, help="Total simulated bonds")
    p_bench.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_bench.add_argument("--shock", type=float, default=1.0, help="Regime spread shock multiplier")
    p_bench.add_argument("--output-json", type=Path, default=None, help="Optional JSON report path")

    p_csv = sub.add_parser("score-csv", help="Fit and score an external CSV observation file")
    p_csv.add_argument("--input-csv", type=Path, required=True, help="CSV with bond & quote columns")
    p_csv.add_argument("--val-date", type=str, default="2026-06-15", help="Valuation YYYY-MM-DD")
    p_csv.add_argument("--output-json", type=Path, default=None, help="Optional JSON output")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "run"

    if cmd in ("run", "benchmark"):
        shock = getattr(args, "shock", 1.0)
        report = run_benchmark(n_bonds=args.n_bonds, seed=args.seed, spread_shock_mult=shock)
        _print_report(report)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        return 0

    if cmd == "score-csv":
        val_d = date.fromisoformat(args.val_date)
        obs = _load_csv_universe(args.input_csv)
        curve = SovereignYieldCurve.fit(
            [0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
            [0.058, 0.060, 0.062, 0.064, 0.066, 0.067],
        )
        engine = IlliquidValuationEngine(curve=curve).fit(obs, val_d)
        out = []
        for item in obs:
            age = float(max(0, (val_d - item.quote_date).days) + item.days_since_trade)
            res = engine.value_bond(item.bond, val_d, days_since_last_trade=age)
            iv90 = res.interval(0.90)
            out.append(
                {
                    "bond_id": res.bond_id,
                    "liquidity_tier": res.liquidity_tier.value,
                    "point_spread_bps": round(res.point_spread_bps, 2),
                    "dirty_price": round(res.dirty_price, 4),
                    "clean_price": round(res.clean_price, 4),
                    "dv01": round(res.dv01, 5),
                    "ci90_spread_bps": [round(iv90.spread_lower_bps, 2), round(iv90.spread_upper_bps, 2)],
                    "ci90_price": [round(iv90.price_lower, 4), round(iv90.price_upper, 4)],
                }
            )
        payload = json.dumps(out, indent=2)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(payload, encoding="utf-8")
        else:
            print(payload)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
