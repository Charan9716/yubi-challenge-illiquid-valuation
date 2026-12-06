"""End-to-end Illiquid Asset Valuation & Uncertainty Calibration inference pipeline."""

from __future__ import annotations

from datetime import date
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .calibration import DEFAULT_CONFIDENCE_LEVELS, ConformalCalibrator
from .fixed_income import price_bond, year_fraction
from .spread_model import HybridSpreadModel
from .types import (
    BondSpec,
    ConfidenceInterval,
    MarketObservation,
    ValuationResult,
)
from .yield_curve import SovereignYieldCurve


class IlliquidValuationEngine:
    """Unified valuation engine combining NSS curve, Bayesian/kernel spread model,
    Mondrian conformal calibration, and exact cash-flow/convexity propagation.
    """

    def __init__(
        self,
        curve: SovereignYieldCurve,
        spread_model: Optional[HybridSpreadModel] = None,
        calibrator: Optional[ConformalCalibrator] = None,
        confidence_levels: Sequence[float] = DEFAULT_CONFIDENCE_LEVELS,
    ) -> None:
        self.curve = curve
        self.spread_model = spread_model or HybridSpreadModel()
        self.calibrator = calibrator or ConformalCalibrator(levels=confidence_levels)
        self.confidence_levels = tuple(sorted(confidence_levels))
        self._is_fitted = False

    def fit(
        self,
        observations: Sequence[MarketObservation],
        valuation_date: date,
        cal_fraction: float = 0.25,
        seed: int = 42,
    ) -> "IlliquidValuationEngine":
        """Fit spread inference model on training split and conformal calibrator on
        a strictly disjoint out-of-sample calibration split.
        """
        n = len(observations)
        if n < 30:
            raise ValueError("At least 30 observations required for train/calibration split")
        if not (0.1 <= cal_fraction <= 0.5):
            raise ValueError("cal_fraction must be within [0.1, 0.5]")

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_cal = max(10, int(round(n * cal_fraction)))
        cal_idx = perm[:n_cal]
        train_idx = perm[n_cal:]

        train_obs = [observations[int(i)] for i in train_idx]
        cal_obs = [observations[int(i)] for i in cal_idx]

        self.spread_model.fit(train_obs, valuation_date)

        cal_preds = [
            self.spread_model.predict(
                obs.bond,
                valuation_date,
                days_since_last_trade=max(
                    0.0, obs.days_since_trade + max(0, (valuation_date - obs.quote_date).days)
                ),
            )
            for obs in cal_obs
        ]
        cal_true_spreads = [obs.observed_spread_bps for obs in cal_obs]
        self.calibrator.fit(cal_preds, cal_true_spreads)
        self._is_fitted = True
        return self

    def _effective_tenor(self, bond: BondSpec, valuation_date: date) -> float:
        horizon = (
            bond.call_date
            if (bond.is_callable and bond.call_date is not None and bond.call_date > valuation_date)
            else bond.maturity_date
        )
        return max(year_fraction(valuation_date, horizon, bond.day_count), 0.05)

    def value_bond(
        self,
        bond: BondSpec,
        valuation_date: date,
        days_since_last_trade: float = 30.0,
        last_observed_spread_bps: Optional[float] = None,
    ) -> ValuationResult:
        """Price a single illiquid fixed-income asset with calibrated confidence intervals."""
        if not self._is_fitted:
            raise RuntimeError("IlliquidValuationEngine must be fitted before valuing assets")

        tau = self._effective_tenor(bond, valuation_date)
        rf_yield = float(self.curve.zero_rate(tau))

        pred = self.spread_model.predict(
            bond=bond,
            ref_date=valuation_date,
            days_since_last_trade=days_since_last_trade,
            last_observed_spread_bps=last_observed_spread_bps,
        )

        point_ytm = rf_yield + pred.point_spread_bps * 1e-4
        dirty, clean, acc, mac_dur, mod_dur, dv01, conv = price_bond(
            bond, valuation_date, point_ytm
        )

        # Propagate log-spread conformal bounds through exact nonlinear bond pricer
        # (Higher spread -> lower price; lower spread -> higher price)
        intervals: dict[float, ConfidenceInterval] = {}
        for lvl in self.confidence_levels:
            s_low_bps, s_high_bps = self.calibrator.spread_bounds_bps(pred, lvl)
            y_low = rf_yield + s_low_bps * 1e-4
            y_high = rf_yield + s_high_bps * 1e-4

            p_upper, _, _, _, _, _, _ = price_bond(bond, valuation_date, y_low)
            p_lower, _, _, _, _, _, _ = price_bond(bond, valuation_date, y_high)

            # Enforce ordering guard in case extreme deep-discount regimes converge
            if p_lower > p_upper:
                p_lower, p_upper = p_upper, p_lower

            intervals[lvl] = ConfidenceInterval(
                level=lvl,
                spread_lower_bps=s_low_bps,
                spread_upper_bps=s_high_bps,
                price_lower=p_lower,
                price_upper=p_upper,
                yield_lower=y_low,
                yield_upper=y_high,
            )

        # Convert log-space std components to approximate bps standard deviation via delta method
        scale_bps = pred.point_spread_bps
        return ValuationResult(
            bond_id=bond.bond_id,
            valuation_date=valuation_date,
            liquidity_tier=pred.liquidity_tier,
            days_since_last_trade=float(days_since_last_trade),
            effective_sample_size=pred.effective_sample_size,
            risk_free_yield=rf_yield,
            point_spread_bps=pred.point_spread_bps,
            point_yield=point_ytm,
            dirty_price=dirty,
            clean_price=clean,
            accrued_interest=acc,
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            dv01=dv01,
            convexity=conv,
            spread_std_bps=scale_bps * pred.log_spread_std,
            epistemic_std_bps=scale_bps * pred.epistemic_log_std,
            aleatoric_std_bps=scale_bps * pred.aleatoric_log_std,
            staleness_std_bps=scale_bps * pred.staleness_log_std,
            intervals=intervals,
        )

    def value_portfolio(
        self,
        items: Sequence[Tuple[BondSpec, float, Optional[float]]],
        valuation_date: date,
    ) -> List[ValuationResult]:
        """Batch-evaluate a portfolio of (bond, days_since_last_trade, optional_last_spread)."""
        return [
            self.value_bond(
                bond=b,
                valuation_date=valuation_date,
                days_since_last_trade=age,
                last_observed_spread_bps=last_s,
            )
            for b, age, last_s in items
        ]
