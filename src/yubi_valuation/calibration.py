"""Mondrian Stratified Normalized Conformal Prediction & Calibration Diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import kstest, norm

from .spread_model import SpreadPrediction
from .types import LiquidityTier


DEFAULT_CONFIDENCE_LEVELS: Tuple[float, ...] = (0.50, 0.80, 0.90, 0.95)


@dataclass(frozen=True)
class CalibrationMetrics:
    """Comprehensive out-of-sample probabilistic calibration and accuracy report."""

    n_samples: int
    spread_mae_bps: float
    spread_rmse_bps: float
    price_mae: float
    price_rmse: float
    coverage_by_level: Dict[float, float]
    avg_price_width_by_level: Dict[float, float]
    winkler_score_90: float
    crps_log_spread: float
    pit_ks_pvalue: float
    miscalibration_ece: float
    coverage_by_tier_90: Dict[str, float]


def _finite_sample_quantile(scores: np.ndarray, level: float) -> float:
    """Compute exact split-conformal finite-sample quantile Q_{(n+1)*(1-alpha)/n}."""
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty score array")
    sorted_scores = np.sort(scores)
    rank = int(np.ceil((n + 1) * level))
    idx = min(max(rank - 1, 0), n - 1)
    return float(sorted_scores[idx])


class ConformalCalibrator:
    """Distribution-free finite-sample uncertainty calibrator in log-spread space.

    Uses normalized nonconformity scores R_i = |log(s_i) - mu_i| / sigma_raw_i
    stratified by LiquidityTier (Mondrian conformal prediction) so illiquid
    assets retain exact finite-sample coverage without pooled dilution.
    """

    def __init__(
        self,
        levels: Sequence[float] = DEFAULT_CONFIDENCE_LEVELS,
        min_stratum_samples: int = 20,
    ) -> None:
        self.levels = tuple(sorted(float(lvl) for lvl in levels))
        self.min_stratum_samples = min_stratum_samples
        self._global_quantiles: Dict[float, float] = {}
        self._tier_quantiles: Dict[LiquidityTier, Dict[float, float]] = {}

    def fit(
        self,
        predictions: Sequence[SpreadPrediction],
        true_spreads_bps: Sequence[float],
    ) -> "ConformalCalibrator":
        """Calibrate conformal multipliers on an out-of-sample exchangeability split."""
        if len(predictions) != len(true_spreads_bps):
            raise ValueError("predictions and true_spreads_bps must have identical length")
        if len(predictions) < 10:
            raise ValueError("At least 10 calibration samples required")

        true_logs = np.log(np.maximum(np.asarray(true_spreads_bps, dtype=np.float64), 1e-3))
        pred_logs = np.array([p.log_spread_mean for p in predictions], dtype=np.float64)
        pred_stds = np.array([max(p.log_spread_std, 1e-6) for p in predictions], dtype=np.float64)
        tiers = [p.liquidity_tier for p in predictions]

        scores = np.abs(true_logs - pred_logs) / pred_stds

        # Global quantiles (guaranteed non-decreasing across sorted levels)
        self._global_quantiles = {
            lvl: _finite_sample_quantile(scores, lvl) for lvl in self.levels
        }

        self._tier_quantiles = {}
        for tier in LiquidityTier:
            mask = np.array([t == tier for t in tiers], dtype=bool)
            n_tier = int(np.sum(mask))
            if n_tier >= self.min_stratum_samples:
                tier_scores = scores[mask]
                self._tier_quantiles[tier] = {
                    lvl: _finite_sample_quantile(tier_scores, lvl) for lvl in self.levels
                }
            elif n_tier > 0:
                # Smooth shrinkage between sparse stratum quantile and global quantile
                alpha_mix = n_tier / float(self.min_stratum_samples)
                tier_scores = scores[mask]
                self._tier_quantiles[tier] = {
                    lvl: alpha_mix * _finite_sample_quantile(tier_scores, lvl)
                    + (1.0 - alpha_mix) * self._global_quantiles[lvl]
                    for lvl in self.levels
                }
            else:
                self._tier_quantiles[tier] = dict(self._global_quantiles)

        return self

    def multiplier(self, tier: LiquidityTier, level: float) -> float:
        """Return calibrated normalized half-width multiplier for (tier, level)."""
        if not self._global_quantiles:
            raise RuntimeError("ConformalCalibrator must be fitted before calling multiplier()")
        if level not in self._global_quantiles:
            raise KeyError(f"Unsupported confidence level: {level}")
        return self._tier_quantiles.get(tier, self._global_quantiles)[level]

    def spread_bounds_bps(
        self,
        pred: SpreadPrediction,
        level: float,
        min_spread_bps: float = 1.0,
        max_spread_bps: float = 10000.0,
    ) -> Tuple[float, float]:
        """Compute strictly positive calibrated spread interval [lower_bps, upper_bps]."""
        q = self.multiplier(pred.liquidity_tier, level)
        half_w = q * pred.log_spread_std
        s_low = float(np.clip(np.exp(pred.log_spread_mean - half_w), min_spread_bps, max_spread_bps))
        s_high = float(np.clip(np.exp(pred.log_spread_mean + half_w), min_spread_bps, max_spread_bps))
        return s_low, s_high


def evaluate_calibration(
    true_spreads_bps: Sequence[float],
    true_prices: Sequence[float],
    results: Sequence["ValuationResult"],  # type: ignore[name-defined]
) -> CalibrationMetrics:
    """Compute point-accuracy, conformal coverage, Winkler score, CRPS, and PIT stats."""
    n = len(results)
    if n == 0:
        raise ValueError("Cannot evaluate calibration on zero samples")

    t_spread = np.asarray(true_spreads_bps, dtype=np.float64)
    p_spread = np.array([r.point_spread_bps for r in results], dtype=np.float64)
    t_price = np.asarray(true_prices, dtype=np.float64)
    p_price = np.array([r.dirty_price for r in results], dtype=np.float64)

    spread_err = p_spread - t_spread
    price_err = p_price - t_price

    levels = sorted(results[0].intervals.keys())
    coverage_by_level: Dict[float, float] = {}
    avg_width_by_level: Dict[float, float] = {}

    for lvl in levels:
        covered = np.array(
            [
                r.intervals[lvl].price_lower - 1e-9 <= tp <= r.intervals[lvl].price_upper + 1e-9
                for r, tp in zip(results, t_price)
            ],
            dtype=np.float64,
        )
        widths = np.array(
            [r.intervals[lvl].price_upper - r.intervals[lvl].price_lower for r in results],
            dtype=np.float64,
        )
        coverage_by_level[lvl] = float(np.mean(covered))
        avg_width_by_level[lvl] = float(np.mean(widths))

    # Winkler interval score at 90% level (lower is better)
    lvl_w = 0.90 if 0.90 in levels else levels[-1]
    alpha_w = 1.0 - lvl_w
    winkler_vals: List[float] = []
    for r, tp in zip(results, t_price):
        iv = r.intervals[lvl_w]
        width = iv.price_upper - iv.price_lower
        if tp < iv.price_lower:
            winkler_vals.append(width + (2.0 / alpha_w) * (iv.price_lower - tp))
        elif tp > iv.price_upper:
            winkler_vals.append(width + (2.0 / alpha_w) * (tp - iv.price_upper))
        else:
            winkler_vals.append(width)

    # Analytical Gaussian CRPS in log-spread space using calibrated effective std
    # Effective std scaled by 90% conformal factor / z_{0.95}
    z_95 = float(norm.ppf(0.95))
    crps_vals: List[float] = []
    pit_vals: List[float] = []
    for r, ts in zip(results, t_spread):
        iv = r.intervals[lvl_w]
        half_log = 0.5 * (
            np.log(max(iv.spread_upper_bps, 1e-6)) - np.log(max(iv.spread_lower_bps, 1e-6))
        )
        eff_sigma = max(half_log / z_95, 1e-6)
        mu_log = np.log(max(r.point_spread_bps, 1e-6))
        y_log = np.log(max(ts, 1e-6))
        z = (y_log - mu_log) / eff_sigma
        crps_i = eff_sigma * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
        crps_vals.append(float(crps_i))
        pit_vals.append(float(norm.cdf(z)))

    ks_res = kstest(pit_vals, "uniform")
    ece = float(np.mean([abs(coverage_by_level[lvl] - lvl) for lvl in levels]))

    cov_by_tier: Dict[str, float] = {}
    for tier in LiquidityTier:
        tier_pairs = [
            (r, tp) for r, tp in zip(results, t_price) if r.liquidity_tier == tier
        ]
        if tier_pairs:
            cov_by_tier[tier.value] = float(
                np.mean(
                    [
                        r.intervals[lvl_w].price_lower - 1e-9 <= tp <= r.intervals[lvl_w].price_upper + 1e-9
                        for r, tp in tier_pairs
                    ]
                )
            )

    return CalibrationMetrics(
        n_samples=n,
        spread_mae_bps=float(np.mean(np.abs(spread_err))),
        spread_rmse_bps=float(np.sqrt(np.mean(spread_err ** 2))),
        price_mae=float(np.mean(np.abs(price_err))),
        price_rmse=float(np.sqrt(np.mean(price_err ** 2))),
        coverage_by_level=coverage_by_level,
        avg_price_width_by_level=avg_width_by_level,
        winkler_score_90=float(np.mean(winkler_vals)),
        crps_log_spread=float(np.mean(crps_vals)),
        pit_ks_pvalue=float(ks_res.pvalue),
        miscalibration_ece=ece,
        coverage_by_tier_90=cov_by_tier,
    )
