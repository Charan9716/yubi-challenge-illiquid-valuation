"""Realistic multi-sector illiquid fixed-income market & quote generator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Tuple

import numpy as np

from .fixed_income import price_bond, year_fraction
from .types import (
    RATING_SCORE_MAP,
    SENIORITY_RANK_MAP,
    BondSpec,
    DayCountConvention,
    MarketObservation,
    Seniority,
)
from .yield_curve import SovereignYieldCurve


SECTORS: Tuple[str, ...] = (
    "Financials",
    "NBFC",
    "Infrastructure",
    "Energy",
    "Technology",
    "Industrials",
    "Healthcare",
    "Utilities",
)

SECTOR_SPREAD_PREMIUM_LOG: Dict[str, float] = {
    "Utilities": -0.10,
    "Technology": -0.05,
    "Healthcare": -0.02,
    "Industrials": 0.04,
    "Financials": 0.08,
    "Energy": 0.12,
    "Infrastructure": 0.16,
    "NBFC": 0.22,
}

RATINGS_POOL: Tuple[str, ...] = (
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "A-",
    "BBB+",
    "BBB",
    "BBB-",
    "BB+",
    "BB",
    "BB-",
    "B+",
    "B",
    "CCC",
)


@dataclass(frozen=True)
class SimulatedMarket:
    """Simulated sovereign curve, observed market prints, and out-of-sample test targets."""

    valuation_date: date
    curve: SovereignYieldCurve
    sovereign_tenors: np.ndarray
    sovereign_yields: np.ndarray
    train_observations: List[MarketObservation]
    test_bonds: List[BondSpec]
    test_days_since_trade: List[float]
    test_true_spreads_bps: List[float]
    test_true_prices: List[float]


def _latent_fair_spread_bps(
    bond: BondSpec,
    val_date: date,
    issuer_effect: float,
    spread_shock_mult: float = 1.0,
) -> float:
    """Structural latent fair-value credit spread generator (unknown to the engine)."""
    tau = max(year_fraction(val_date, bond.maturity_date, bond.day_count), 0.1)
    r_score = RATING_SCORE_MAP[bond.rating]
    hy_kink = max(0.0, r_score - 10.0)
    sen_rank = SENIORITY_RANK_MAP[bond.seniority]

    # Realistic credit spread structure in log-bps space
    log_s = (
        3.05
        + 0.135 * r_score
        + 0.065 * hy_kink
        + 0.18 * np.log(tau)
        + 0.16 * sen_rank
        + 0.09 * (1.0 if bond.is_callable else 0.0)
        - 0.08 * np.log(max(bond.issue_size_mm, 10.0) / 250.0)
        + SECTOR_SPREAD_PREMIUM_LOG.get(bond.sector, 0.05)
        + issuer_effect
    )
    return float(np.clip(np.exp(log_s) * spread_shock_mult, 8.0, 4500.0))


def simulate_fixed_income_market(
    n_train: int = 750,
    n_test: int = 250,
    seed: int = 42,
    valuation_date: date = date(2026, 6, 15),
    outlier_rate: float = 0.03,
    spread_shock_mult: float = 1.0,
) -> SimulatedMarket:
    """Generate a realistic corporate/illiquid bond universe with sparse/stale quotes."""
    rng = np.random.default_rng(seed)

    # 1. Sovereign benchmark curve (slightly upward sloping with mid-belly hump)
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    true_zero = (
        0.064
        - 0.011 * np.exp(-tenors / 1.8)
        + 0.008 * (tenors / 2.2) * np.exp(-tenors / 2.2)
    )
    noisy_zero = true_zero + rng.normal(0.0, 0.00025, size=len(tenors))
    curve = SovereignYieldCurve.fit(tenors, noisy_zero)

    # 2. Latent issuer pool (multiple bonds per issuer across the curve)
    n_issuers = max(40, (n_train + n_test) // 5)
    issuers = [f"ISSUER_{k:03d}" for k in range(n_issuers)]
    issuer_sector = {iss: str(rng.choice(SECTORS)) for iss in issuers}
    issuer_rating = {
        iss: str(
            rng.choice(
                RATINGS_POOL,
                p=[
                    0.03, 0.04, 0.06, 0.07,
                    0.09, 0.11, 0.11,
                    0.12, 0.12, 0.09,
                    0.05, 0.04, 0.03,
                    0.02, 0.01, 0.01,
                ],
            )
        )
        for iss in issuers
    }
    issuer_effect = {iss: float(rng.normal(0.0, 0.085)) for iss in issuers}

    seniorities = list(Seniority)
    day_counts = list(DayCountConvention)

    def make_bond(idx: int) -> Tuple[BondSpec, float]:
        iss = issuers[int(rng.integers(0, n_issuers))]
        base_r_idx = RATINGS_POOL.index(issuer_rating[iss])
        # Occasional notch difference for subordinated tranches
        sen = seniorities[int(rng.choice(4, p=[0.20, 0.55, 0.10, 0.15]))]
        notch_shift = 1 if sen in (Seniority.SUBORDINATED, Seniority.TIER2) else 0
        rating = RATINGS_POOL[min(base_r_idx + notch_shift, len(RATINGS_POOL) - 1)]

        issue_age_days = int(rng.integers(60, 1800))
        issue_d = valuation_date - timedelta(days=issue_age_days)
        rem_years = float(rng.uniform(0.75, 15.0))
        mat_d = valuation_date + timedelta(days=int(round(rem_years * 365)))

        freq = int(rng.choice([0, 1, 2, 4], p=[0.08, 0.27, 0.55, 0.10]))
        dc = day_counts[int(rng.integers(0, len(day_counts)))]
        issue_size = float(np.exp(rng.normal(np.log(220.0), 0.75)))
        issue_size = float(np.clip(issue_size, 25.0, 2000.0))

        is_callable = bool(rng.random() < 0.20 and rem_years > 2.5)
        call_d = (
            valuation_date + timedelta(days=int(round(rem_years * 0.6 * 365)))
            if is_callable
            else None
        )
        call_p = 101.5 if is_callable else None

        # Coupon roughly aligned with issuance-era yield
        rf_approx = float(curve.zero_rate(rem_years))
        fair_approx = _latent_fair_spread_bps(
            BondSpec(
                bond_id="TMP",
                issuer=iss,
                sector=issuer_sector[iss],
                rating=rating,
                seniority=sen,
                coupon_rate=0.05,
                frequency=freq,
                day_count=dc,
                issue_date=issue_d,
                maturity_date=mat_d,
                issue_size_mm=issue_size,
            ),
            valuation_date,
            issuer_effect[iss],
        )
        cpn = (
            0.0
            if freq == 0
            else float(np.clip(rf_approx + fair_approx * 1e-4 + rng.normal(0.0, 0.006), 0.02, 0.16))
        )

        spec = BondSpec(
            bond_id=f"BOND_{idx:05d}",
            issuer=iss,
            sector=issuer_sector[iss],
            rating=rating,
            seniority=sen,
            coupon_rate=round(cpn, 5),
            frequency=freq,
            day_count=dc,
            issue_date=issue_d,
            maturity_date=mat_d,
            face_value=100.0,
            issue_size_mm=round(issue_size, 2),
            is_callable=is_callable,
            call_date=call_d,
            call_price=call_p,
        )
        return spec, issuer_effect[iss]

    # 3. Generate Training Observations (with realistic staleness + outlier contamination)
    train_obs: List[MarketObservation] = []
    for i in range(n_train):
        bond, iss_eff = make_bond(i)
        true_s = _latent_fair_spread_bps(bond, valuation_date, iss_eff, spread_shock_mult)
        # Illiquid smaller issues have staler quotes
        mean_age = 35.0 * (250.0 / max(bond.issue_size_mm, 30.0)) ** 0.45
        age_days = float(np.clip(rng.exponential(mean_age), 0.0, 180.0))
        quote_d = valuation_date - timedelta(days=int(round(age_days)))

        # Quote observation noise: aleatoric dispersion + diffusive staleness drift
        noise_std = np.sqrt(0.065 ** 2 + (0.011 ** 2) * age_days)
        obs_log = np.log(true_s) + rng.normal(0.0, noise_std)
        if rng.random() < outlier_rate:
            # Contaminated fat-finger or distressed block print
            obs_log += rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.05)

        obs_spread = float(np.clip(np.exp(obs_log), 5.0, 5000.0))
        bid_ask = float(np.clip(6.0 + 0.4 * age_days + 0.03 * obs_spread, 4.0, 180.0))
        qual = float(np.clip(1.0 - 0.003 * age_days, 0.25, 1.0))

        train_obs.append(
            MarketObservation(
                bond=bond,
                quote_date=quote_d,
                observed_spread_bps=obs_spread,
                bid_ask_bps=bid_ask,
                quote_quality=qual,
                days_since_trade=0.0,
            )
        )

    # 4. Generate Out-of-Sample Test Bonds
    test_bonds: List[BondSpec] = []
    test_ages: List[float] = []
    test_true_spreads: List[float] = []
    test_true_prices: List[float] = []

    for j in range(n_test):
        bond, iss_eff = make_bond(n_train + j)
        base_s = _latent_fair_spread_bps(bond, valuation_date, iss_eff, spread_shock_mult)
        mean_age = 32.0 * (250.0 / max(bond.issue_size_mm, 30.0)) ** 0.45
        age_days = float(np.clip(rng.exponential(mean_age), 0.0, 180.0))

        # Realized latent spread on valuation date includes idiosyncratic + diffusive shock
        realized_std = np.sqrt(0.065 ** 2 + (0.011 ** 2) * age_days)
        realized_s = float(
            np.clip(np.exp(np.log(base_s) + rng.normal(0.0, realized_std)), 5.0, 5000.0)
        )

        horizon = (
            bond.call_date
            if (bond.is_callable and bond.call_date is not None and bond.call_date > valuation_date)
            else bond.maturity_date
        )
        tau = max(year_fraction(valuation_date, horizon, bond.day_count), 0.05)
        rf_y = float(curve.zero_rate(tau))
        true_ytm = rf_y + realized_s * 1e-4
        dirty_p, _, _, _, _, _, _ = price_bond(bond, valuation_date, true_ytm)

        test_bonds.append(bond)
        test_ages.append(age_days)
        test_true_spreads.append(realized_s)
        test_true_prices.append(dirty_p)

    return SimulatedMarket(
        valuation_date=valuation_date,
        curve=curve,
        sovereign_tenors=tenors,
        sovereign_yields=noisy_zero,
        train_observations=train_obs,
        test_bonds=test_bonds,
        test_days_since_trade=test_ages,
        test_true_spreads_bps=test_true_spreads,
        test_true_prices=test_true_prices,
    )
