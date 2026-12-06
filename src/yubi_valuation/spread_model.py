"""Hybrid Bayesian Ridge + Staleness-Aware Comparable Kernel credit spread inference."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .fixed_income import year_fraction
from .types import (
    RATING_SCORE_MAP,
    SENIORITY_RANK_MAP,
    BondSpec,
    LiquidityTier,
    MarketObservation,
)


@dataclass(frozen=True)
class SpreadPrediction:
    """Raw (uncalibrated) log-spread and spread-space uncertainty decomposition."""

    log_spread_mean: float
    point_spread_bps: float
    log_spread_std: float
    epistemic_log_std: float
    aleatoric_log_std: float
    staleness_log_std: float
    effective_sample_size: float
    liquidity_tier: LiquidityTier


def classify_liquidity_tier(days_since_trade: float, issue_size_mm: float) -> LiquidityTier:
    """Assign instrument to a liquidity regime for Mondrian stratification."""
    if days_since_trade <= 7.0 and issue_size_mm >= 300.0:
        return LiquidityTier.LIQUID
    if days_since_trade <= 30.0 and issue_size_mm >= 120.0:
        return LiquidityTier.SEMI_LIQUID
    return LiquidityTier.ILLIQUID


class HybridSpreadModel:
    """Two-stage illiquid credit spread inference engine in log-spread space.

    Stage 1: Robust IRLS Bayesian Ridge Regression over structural bond factors
             (rating, IG/HY kink, log-tenor, seniority, callability, size, sector)
             producing closed-form posterior mean and epistemic covariance.
    Stage 2: Staleness- and quality-weighted comparable-bond Nadaraya-Watson residual
             kernel with effective-sample-size (N_eff) shrinkage back to the prior.
    """

    def __init__(
        self,
        ridge_alpha: float = 2.0,
        time_decay_lambda: float = 0.025,
        huber_delta: float = 0.35,
        kernel_prior_strength: float = 8.0,
        daily_log_drift_vol: float = 0.012,
        min_spread_bps: float = 5.0,
        max_spread_bps: float = 5000.0,
    ) -> None:
        self.ridge_alpha = ridge_alpha
        self.time_decay_lambda = time_decay_lambda
        self.huber_delta = huber_delta
        self.kernel_prior_strength = kernel_prior_strength
        self.daily_log_drift_vol = daily_log_drift_vol
        self.min_spread_bps = min_spread_bps
        self.max_spread_bps = max_spread_bps

        self._sectors: List[str] = []
        self._beta: Optional[np.ndarray] = None
        self._post_cov: Optional[np.ndarray] = None
        self._global_resid_var: float = 0.04

        # Cached comparable universe arrays for vectorized Stage-2 scoring
        self._obs_bonds: List[BondSpec] = []
        self._obs_ratings: Optional[np.ndarray] = None
        self._obs_log_tenors: Optional[np.ndarray] = None
        self._obs_seniorities: Optional[np.ndarray] = None
        self._obs_sectors: List[str] = []
        self._obs_issuers: List[str] = []
        self._obs_weights: Optional[np.ndarray] = None
        self._obs_residuals: Optional[np.ndarray] = None

    def _featurize(self, bond: BondSpec, ref_date: date) -> Tuple[np.ndarray, float, float]:
        """Extract structural design row, rating_score, and tenor_years."""
        tau = max(year_fraction(ref_date, bond.maturity_date, bond.day_count), 0.05)
        r_score = RATING_SCORE_MAP[bond.rating]
        hy_kink = max(0.0, r_score - 10.0)
        sen_rank = SENIORITY_RANK_MAP[bond.seniority]
        log_size = float(np.log(max(bond.issue_size_mm, 1.0) / 250.0))
        callable_flag = 1.0 if bond.is_callable else 0.0

        base_feats = [
            1.0,
            r_score / 10.0,
            hy_kink / 10.0,
            float(np.log(tau)),
            float(np.sqrt(tau)),
            sen_rank / 3.0,
            callable_flag,
            log_size,
            bond.coupon_rate * 10.0,
        ]
        sector_vec = [1.0 if bond.sector == sec else 0.0 for sec in self._sectors]
        return np.array(base_feats + sector_vec, dtype=np.float64), r_score, tau

    def fit(self, observations: Sequence[MarketObservation], ref_date: date) -> "HybridSpreadModel":
        """Fit Bayesian Ridge prior and build comparable-bond kernel index."""
        if len(observations) < 10:
            raise ValueError("At least 10 market observations required to fit HybridSpreadModel")

        # Fix sector vocabulary from training observations
        self._sectors = sorted({obs.bond.sector for obs in observations})

        n = len(observations)
        feat_rows: List[np.ndarray] = []
        y_log = np.empty(n, dtype=np.float64)
        obs_w = np.empty(n, dtype=np.float64)
        ratings = np.empty(n, dtype=np.float64)
        log_tenors = np.empty(n, dtype=np.float64)
        seniorities = np.empty(n, dtype=np.float64)

        self._obs_bonds = []
        self._obs_sectors = []
        self._obs_issuers = []

        for i, obs in enumerate(observations):
            row, r_score, tau = self._featurize(obs.bond, ref_date)
            feat_rows.append(row)
            clamped_spread = np.clip(obs.observed_spread_bps, self.min_spread_bps, self.max_spread_bps)
            y_log[i] = float(np.log(clamped_spread))

            age = max(0.0, obs.days_since_trade + max(0, (ref_date - obs.quote_date).days))
            time_w = float(np.exp(-self.time_decay_lambda * age))
            bid_ask_var = max((obs.bid_ask_bps / max(clamped_spread, 10.0)) ** 2, 1e-4)
            qual = float(np.clip(obs.quote_quality, 0.05, 1.0))
            obs_w[i] = max(time_w * qual / (1.0 + 10.0 * bid_ask_var), 1e-4)

            ratings[i] = r_score
            log_tenors[i] = float(np.log(tau))
            seniorities[i] = SENIORITY_RANK_MAP[obs.bond.seniority]
            self._obs_bonds.append(obs.bond)
            self._obs_sectors.append(obs.bond.sector)
            self._obs_issuers.append(obs.bond.issuer)

        X = np.vstack(feat_rows)
        d = X.shape[1]

        # Regularization matrix: unpenalized intercept at index 0
        pen = np.full(d, self.ridge_alpha, dtype=np.float64)
        pen[0] = 1e-6
        Lambda = np.diag(pen)

        # Robust IRLS (3 iterations) to protect against anomalous/fat-finger prints
        irls_w = obs_w.copy()
        beta = np.zeros(d, dtype=np.float64)
        XtWX_inv = np.eye(d, dtype=np.float64)

        for _ in range(4):
            W_X = X * irls_w[:, None]
            A = X.T @ W_X + Lambda
            b = W_X.T @ y_log
            beta = np.linalg.solve(A, b)
            resid = y_log - X @ beta
            abs_r = np.abs(resid)
            huber_scale = np.where(abs_r <= self.huber_delta, 1.0, self.huber_delta / np.maximum(abs_r, 1e-9))
            irls_w = obs_w * huber_scale

        W_X = X * irls_w[:, None]
        A_final = X.T @ W_X + Lambda
        XtWX_inv = np.linalg.inv(A_final)
        resid_final = y_log - X @ beta

        # Weighted residual variance estimate with degrees-of-freedom adjustment
        eff_n = float(np.sum(irls_w))
        dof = max(eff_n - float(np.trace(XtWX_inv @ (X.T @ W_X))), 1.0)
        resid_var = float(np.sum(irls_w * (resid_final ** 2)) / dof)
        resid_var = float(np.clip(resid_var, 1e-4, 1.0))

        self._beta = beta
        self._post_cov = resid_var * 0.5 * (XtWX_inv + XtWX_inv.T)
        self._global_resid_var = resid_var

        self._obs_ratings = ratings
        self._obs_log_tenors = log_tenors
        self._obs_seniorities = seniorities
        self._obs_weights = irls_w
        self._obs_residuals = resid_final
        return self

    def predict(
        self,
        bond: BondSpec,
        ref_date: date,
        days_since_last_trade: float = 30.0,
        last_observed_spread_bps: Optional[float] = None,
    ) -> SpreadPrediction:
        """Infer log-spread point estimate and decomposed uncertainty components."""
        if self._beta is None or self._post_cov is None or self._obs_weights is None:
            raise RuntimeError("HybridSpreadModel must be fitted before calling predict()")

        age = max(0.0, float(days_since_last_trade))
        tier = classify_liquidity_tier(age, bond.issue_size_mm)

        x, r_score, tau = self._featurize(bond, ref_date)
        prior_log_mean = float(x @ self._beta)
        epistemic_var = float(max(0.0, x @ self._post_cov @ x))

        # Vectorized Stage-2 comparable kernel
        d_rating = (self._obs_ratings - r_score) / 1.5
        d_tenor = (self._obs_log_tenors - np.log(tau)) / 0.65
        d_sen = (self._obs_seniorities - SENIORITY_RANK_MAP[bond.seniority]) / 1.0
        d_sector = np.array(
            [0.0 if sec == bond.sector else 1.5 for sec in self._obs_sectors],
            dtype=np.float64,
        )
        issuer_boost = np.array(
            [3.0 if iss == bond.issuer else 1.0 for iss in self._obs_issuers],
            dtype=np.float64,
        )

        dist_sq = d_rating ** 2 + d_tenor ** 2 + d_sen ** 2 + d_sector ** 2
        kernel_w = self._obs_weights * issuer_boost * np.exp(-0.5 * dist_sq)

        sum_w = float(np.sum(kernel_w))
        sum_w_sq = float(np.sum(kernel_w ** 2))
        n_eff = (sum_w ** 2) / (sum_w_sq + 1e-12) if sum_w > 1e-9 else 0.0

        if sum_w > 1e-9:
            local_resid_mean = float(np.sum(kernel_w * self._obs_residuals) / sum_w)
            local_resid_var = float(
                np.sum(kernel_w * ((self._obs_residuals - local_resid_mean) ** 2)) / sum_w
            )
        else:
            local_resid_mean = 0.0
            local_resid_var = self._global_resid_var

        # Shrinkage blend between global Bayesian prior and comparable residual
        gamma = n_eff / (n_eff + self.kernel_prior_strength)
        model_log_mean = prior_log_mean + gamma * local_resid_mean

        # Aleatoric spread dispersion blends local comparable variance and global baseline
        aleatoric_var = (1.0 - 0.5 * gamma) * self._global_resid_var + 0.5 * gamma * max(
            local_resid_var, 0.25 * self._global_resid_var
        )
        # Epistemic shrinks moderately when rich local comparables exist
        adj_epistemic_var = epistemic_var * (1.0 - 0.4 * gamma)
        # Diffusive staleness uncertainty grows monotonically as sqrt(days_since_trade)
        staleness_var = (self.daily_log_drift_vol ** 2) * age

        model_var = adj_epistemic_var + aleatoric_var + staleness_var

        # Optional Kalman-style precision blend if the bond has its own historical print
        if last_observed_spread_bps is not None and last_observed_spread_bps > 0.0:
            obs_log = float(
                np.log(np.clip(last_observed_spread_bps, self.min_spread_bps, self.max_spread_bps))
            )
            obs_drift_var = max((self.daily_log_drift_vol ** 2) * max(age, 0.05), 1e-5)
            # Precision weighting: live print dominates at age->0, cross-section dominates at large age
            prec_model = 1.0 / max(model_var, 1e-6)
            prec_obs = 1.0 / obs_drift_var
            tot_prec = prec_model + prec_obs
            final_log_mean = (prec_model * model_log_mean + prec_obs * obs_log) / tot_prec
            final_total_var = 1.0 / tot_prec + 0.25 * aleatoric_var
            # Ensure monotonic uncertainty scaling with age for fixed bond
            staleness_log_std = float(np.sqrt(staleness_var))
        else:
            final_log_mean = model_log_mean
            final_total_var = model_var
            staleness_log_std = float(np.sqrt(staleness_var))

        clamped_log_mean = float(
            np.clip(final_log_mean, np.log(self.min_spread_bps), np.log(self.max_spread_bps))
        )
        point_spread_bps = float(np.exp(clamped_log_mean))

        return SpreadPrediction(
            log_spread_mean=clamped_log_mean,
            point_spread_bps=point_spread_bps,
            log_spread_std=float(np.sqrt(max(final_total_var, 1e-6))),
            epistemic_log_std=float(np.sqrt(max(adj_epistemic_var, 0.0))),
            aleatoric_log_std=float(np.sqrt(max(aleatoric_var, 1e-6))),
            staleness_log_std=staleness_log_std,
            effective_sample_size=float(n_eff),
            liquidity_tier=tier,
        )
