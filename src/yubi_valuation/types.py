"""Core domain dataclasses and enumerations for illiquid fixed-income valuation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Dict, Optional, Tuple


class DayCountConvention(str, Enum):
    ACT_365 = "ACT/365"
    ACT_360 = "ACT/360"
    ACT_ACT = "ACT/ACT"
    THIRTY_360 = "30/360"


class Seniority(str, Enum):
    SENIOR_SECURED = "SENIOR_SECURED"
    SENIOR_UNSECURED = "SENIOR_UNSECURED"
    SUBORDINATED = "SUBORDINATED"
    TIER2 = "TIER2"


class LiquidityTier(str, Enum):
    LIQUID = "LIQUID"
    SEMI_LIQUID = "SEMI_LIQUID"
    ILLIQUID = "ILLIQUID"


RATING_SCORE_MAP: Dict[str, float] = {
    "AAA": 1.0,
    "AA+": 2.0,
    "AA": 3.0,
    "AA-": 4.0,
    "A+": 5.0,
    "A": 6.0,
    "A-": 7.0,
    "BBB+": 8.0,
    "BBB": 9.0,
    "BBB-": 10.0,
    "BB+": 11.0,
    "BB": 12.0,
    "BB-": 13.0,
    "B+": 14.0,
    "B": 15.0,
    "B-": 16.0,
    "CCC+": 17.0,
    "CCC": 18.0,
    "CCC-": 19.0,
    "CC": 20.0,
    "C": 21.0,
    "D": 22.0,
}

SENIORITY_RANK_MAP: Dict[Seniority, float] = {
    Seniority.SENIOR_SECURED: 0.0,
    Seniority.SENIOR_UNSECURED: 1.0,
    Seniority.TIER2: 2.0,
    Seniority.SUBORDINATED: 3.0,
}


@dataclass(frozen=True)
class BondSpec:
    """Immutable fixed-income instrument term-sheet specification."""

    bond_id: str
    issuer: str
    sector: str
    rating: str
    seniority: Seniority
    coupon_rate: float  # decimal, e.g., 0.0725 for 7.25%
    frequency: int  # 0 = zero-coupon, 1 = annual, 2 = semi-annual, 4 = quarterly
    day_count: DayCountConvention
    issue_date: date
    maturity_date: date
    face_value: float = 100.0
    issue_size_mm: float = 250.0  # issuance size in USD/INR millions
    is_callable: bool = False
    call_date: Optional[date] = None
    call_price: Optional[float] = None

    def __post_init__(self) -> None:
        if self.rating not in RATING_SCORE_MAP:
            raise ValueError(f"Unsupported credit rating: {self.rating}")
        if self.frequency not in (0, 1, 2, 4):
            raise ValueError(f"Unsupported coupon frequency: {self.frequency}")
        if self.coupon_rate < 0.0:
            raise ValueError(f"Coupon rate cannot be negative: {self.coupon_rate}")
        if self.face_value <= 0.0:
            raise ValueError(f"Face value must be positive: {self.face_value}")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.is_callable and (self.call_date is None or self.call_price is None):
            raise ValueError("Callable bonds require both call_date and call_price")


@dataclass(frozen=True)
class MarketObservation:
    """Observed trade or dealer quote for a fixed-income instrument."""

    bond: BondSpec
    quote_date: date
    observed_spread_bps: float  # credit spread over sovereign curve in bps
    bid_ask_bps: float = 10.0  # dealer bid-ask spread width in bps
    quote_quality: float = 1.0  # (0, 1] reliability weight (e.g., executable trade vs indicative)
    days_since_trade: float = 0.0


@dataclass(frozen=True)
class ConfidenceInterval:
    """Calibrated predictive interval at a specified nominal coverage level."""

    level: float  # e.g., 0.50, 0.80, 0.90, 0.95
    spread_lower_bps: float
    spread_upper_bps: float
    price_lower: float
    price_upper: float
    yield_lower: float
    yield_upper: float


@dataclass(frozen=True)
class ValuationResult:
    """Complete point estimate, risk sensitivities, and calibrated uncertainty output."""

    bond_id: str
    valuation_date: date
    liquidity_tier: LiquidityTier
    days_since_last_trade: float
    effective_sample_size: float
    risk_free_yield: float
    point_spread_bps: float
    point_yield: float
    dirty_price: float
    clean_price: float
    accrued_interest: float
    macaulay_duration: float
    modified_duration: float
    dv01: float
    convexity: float
    spread_std_bps: float
    epistemic_std_bps: float
    aleatoric_std_bps: float
    staleness_std_bps: float
    intervals: Dict[float, ConfidenceInterval] = field(default_factory=dict)

    def interval(self, level: float) -> ConfidenceInterval:
        if level not in self.intervals:
            raise KeyError(f"Confidence level {level} not computed")
        return self.intervals[level]
