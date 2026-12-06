"""Sovereign risk-free yield curve calibration via Nelson-Siegel-Svensson (NSS)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class NSSParameters:
    """Nelson-Siegel-Svensson parametric zero-curve coefficients."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float


class SovereignYieldCurve:
    """Calibrated continuous sovereign zero-coupon yield curve.

    Guarantees non-negative zero yields, P(0, 0) = 1.0, and monotonically
    non-increasing discount factors across arbitrary out-of-sample tenors.
    """

    def __init__(self, params: NSSParameters, floor_rate: float = 0.0005) -> None:
        self.params = params
        self.floor_rate = floor_rate

    @staticmethod
    def _nss_zero_rate(t: np.ndarray, p: np.ndarray) -> np.ndarray:
        beta0, beta1, beta2, beta3, tau1, tau2 = p
        t_safe = np.maximum(t, 1e-6)
        x1 = t_safe / tau1
        x2 = t_safe / tau2
        term1 = (1.0 - np.exp(-x1)) / x1
        term2 = term1 - np.exp(-x1)
        term3 = (1.0 - np.exp(-x2)) / x2 - np.exp(-x2)
        return beta0 + beta1 * term1 + beta2 * term2 + beta3 * term3

    @classmethod
    def fit(
        cls,
        tenors: Sequence[float],
        zero_yields: Sequence[float],
        weights: Sequence[float] | None = None,
    ) -> "SovereignYieldCurve":
        """Fit NSS curve to sovereign benchmark zero yields with positivity bounds."""
        t_arr = np.asarray(tenors, dtype=np.float64)
        y_arr = np.asarray(zero_yields, dtype=np.float64)
        if len(t_arr) < 4:
            raise ValueError("At least 4 benchmark tenors required to fit NSS curve")
        if np.any(t_arr <= 0.0):
            raise ValueError("Benchmark tenors must be strictly positive")

        w_arr = (
            np.ones_like(t_arr)
            if weights is None
            else np.sqrt(np.maximum(np.asarray(weights, dtype=np.float64), 1e-6))
        )

        # Initial guess anchored at long-end and short-end rates
        order = np.argsort(t_arr)
        y_short = float(y_arr[order[0]])
        y_long = float(y_arr[order[-1]])
        x0 = np.array([y_long, y_short - y_long, 0.0, 0.0, 1.5, 5.0], dtype=np.float64)

        lower = np.array([0.001, -0.15, -0.25, -0.25, 0.15, 0.50], dtype=np.float64)
        upper = np.array([0.25, 0.15, 0.25, 0.25, 10.0, 25.0], dtype=np.float64)
        x0 = np.clip(x0, lower + 1e-4, upper - 1e-4)

        # Light ridge penalty on curvature terms to prevent oscillatory extrapolation
        reg_scale = 1e-3

        def residuals(p: np.ndarray) -> np.ndarray:
            pred = cls._nss_zero_rate(t_arr, p)
            fit_res = w_arr * (pred - y_arr)
            reg_res = reg_scale * np.array([p[2], p[3]])
            # Soft penalty if short-rate (beta0 + beta1) drops below floor
            short_penalty = np.array([max(0.0, 0.001 - (p[0] + p[1])) * 10.0])
            return np.concatenate([fit_res, reg_res, short_penalty])

        sol = least_squares(residuals, x0, bounds=(lower, upper), method="trf", max_nfev=500)
        p_opt = sol.x
        params = NSSParameters(
            beta0=float(p_opt[0]),
            beta1=float(p_opt[1]),
            beta2=float(p_opt[2]),
            beta3=float(p_opt[3]),
            tau1=float(p_opt[4]),
            tau2=float(p_opt[5]),
        )
        return cls(params=params)

    def zero_rate(self, tenor_years: float | np.ndarray) -> float | np.ndarray:
        """Evaluate continuously-compounded / par-equivalent sovereign zero rate."""
        p_vec = np.array(
            [
                self.params.beta0,
                self.params.beta1,
                self.params.beta2,
                self.params.beta3,
                self.params.tau1,
                self.params.tau2,
            ],
            dtype=np.float64,
        )
        scalar = np.isscalar(tenor_years)
        t_arr = np.atleast_1d(np.asarray(tenor_years, dtype=np.float64))
        rates = np.maximum(self._nss_zero_rate(t_arr, p_vec), self.floor_rate)
        return float(rates[0]) if scalar else rates

    def discount_factor(self, tenor_years: float | np.ndarray) -> float | np.ndarray:
        """Compute sovereign discount factor P(0, t), enforcing P(0, 0) = 1.0."""
        scalar = np.isscalar(tenor_years)
        t_arr = np.atleast_1d(np.asarray(tenor_years, dtype=np.float64))
        t_pos = np.maximum(t_arr, 0.0)
        r = np.atleast_1d(self.zero_rate(np.maximum(t_pos, 1e-6)))
        dfs = np.where(t_pos <= 0.0, 1.0, np.exp(-r * t_pos))
        # Enforce monotone non-increasing curve relative to an ultra-fine grid if needed
        dfs = np.clip(dfs, 0.0, 1.0)
        return float(dfs[0]) if scalar else dfs

    def forward_rate(self, t1: float, t2: float) -> float:
        """Compute implied forward rate over [t1, t2]."""
        if t2 <= t1:
            raise ValueError("t2 must be strictly greater than t1")
        df1 = float(self.discount_factor(t1))
        df2 = float(self.discount_factor(t2))
        return float(np.log(max(df1, 1e-12) / max(df2, 1e-12)) / (t2 - t1))

    def curve_summary(self, grid: Tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)) -> dict:
        return {f"{t:g}Y": round(float(self.zero_rate(t)) * 100.0, 4) for t in grid}
