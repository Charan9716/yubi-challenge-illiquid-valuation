"""Quantitative benchmarking runner for throughput, latency, and calibration quality."""

from __future__ import annotations

import platform
import time
from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np

from .calibration import CalibrationMetrics, evaluate_calibration
from .pipeline import IlliquidValuationEngine
from .simulator import simulate_fixed_income_market
from .types import ValuationResult


@dataclass(frozen=True)
class BenchmarkReport:
    """End-to-end latency, throughput, and probabilistic calibration benchmark results."""

    environment: Dict[str, str]
    n_train: int
    n_test: int
    fit_time_ms: float
    total_inference_time_ms: float
    throughput_bonds_per_sec: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    calibration: CalibrationMetrics
    sample_valuations: List[Dict[str, object]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "environment": self.environment,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "fit_time_ms": round(self.fit_time_ms, 3),
            "total_inference_time_ms": round(self.total_inference_time_ms, 3),
            "throughput_bonds_per_sec": round(self.throughput_bonds_per_sec, 2),
            "latency_p50_ms": round(self.latency_p50_ms, 4),
            "latency_p95_ms": round(self.latency_p95_ms, 4),
            "latency_p99_ms": round(self.latency_p99_ms, 4),
            "calibration": asdict(self.calibration),
            "sample_valuations": self.sample_valuations,
        }


def run_benchmark(
    n_bonds: int = 1000,
    seed: int = 42,
    spread_shock_mult: float = 1.0,
) -> BenchmarkReport:
    """Run reproducible end-to-end fit + out-of-sample valuation + calibration benchmark."""
    n_train = max(120, int(round(n_bonds * 0.75)))
    n_test = max(40, n_bonds - n_train)

    market = simulate_fixed_income_market(
        n_train=n_train,
        n_test=n_test,
        seed=seed,
        spread_shock_mult=spread_shock_mult,
    )

    engine = IlliquidValuationEngine(curve=market.curve)
    t_fit_start = time.perf_counter()
    engine.fit(market.train_observations, market.valuation_date, cal_fraction=0.25, seed=seed)
    fit_ms = (time.perf_counter() - t_fit_start) * 1000.0

    # Measure per-bond inference latency distribution
    per_bond_ms: List[float] = []
    results: List[ValuationResult] = []
    t_inf_start = time.perf_counter()
    for bond, age in zip(market.test_bonds, market.test_days_since_trade):
        t0 = time.perf_counter()
        res = engine.value_bond(bond, market.valuation_date, days_since_last_trade=age)
        per_bond_ms.append((time.perf_counter() - t0) * 1000.0)
        results.append(res)
    total_inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

    lat_arr = np.asarray(per_bond_ms, dtype=np.float64)
    cal_metrics = evaluate_calibration(
        true_spreads_bps=market.test_true_spreads_bps,
        true_prices=market.test_true_prices,
        results=results,
    )

    samples: List[Dict[str, object]] = []
    for res, ts, tp in list(zip(results, market.test_true_spreads_bps, market.test_true_prices))[:5]:
        iv90 = res.interval(0.90)
        samples.append(
            {
                "bond_id": res.bond_id,
                "tier": res.liquidity_tier.value,
                "days_stale": round(res.days_since_last_trade, 1),
                "n_eff": round(res.effective_sample_size, 1),
                "point_spread_bps": round(res.point_spread_bps, 2),
                "true_spread_bps": round(ts, 2),
                "dirty_price": round(res.dirty_price, 4),
                "true_price": round(tp, 4),
                "ci90_price": [round(iv90.price_lower, 4), round(iv90.price_upper, 4)],
                "ci90_spread_bps": [round(iv90.spread_lower_bps, 2), round(iv90.spread_upper_bps, 2)],
            }
        )

    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }

    return BenchmarkReport(
        environment=env,
        n_train=n_train,
        n_test=n_test,
        fit_time_ms=fit_ms,
        total_inference_time_ms=total_inf_ms,
        throughput_bonds_per_sec=n_test / max(total_inf_ms / 1000.0, 1e-9),
        latency_p50_ms=float(np.percentile(lat_arr, 50)),
        latency_p95_ms=float(np.percentile(lat_arr, 95)),
        latency_p99_ms=float(np.percentile(lat_arr, 99)),
        calibration=cal_metrics,
        sample_valuations=samples,
    )
