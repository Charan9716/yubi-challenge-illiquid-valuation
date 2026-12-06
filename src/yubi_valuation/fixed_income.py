"""Deterministic fixed-income day-count, schedule, pricing, and risk analytics."""

from __future__ import annotations

import calendar
from datetime import date
from typing import List, Tuple

import numpy as np
from scipy.optimize import brentq

from .types import BondSpec, DayCountConvention


def _add_months(d: date, months: int) -> date:
    """Add (or subtract) calendar months while clamping to month end."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(d.day, last_day))


def _is_end_of_month(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def year_fraction(start: date, end: date, convention: DayCountConvention) -> float:
    """Compute exact day-count fraction between two dates under standard conventions."""
    if end <= start:
        return 0.0

    if convention == DayCountConvention.ACT_365:
        return (end - start).days / 365.0
    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0
    if convention == DayCountConvention.THIRTY_360:
        d1 = min(start.day, 30)
        d2 = 30 if (end.day == 31 and d1 == 30) else end.day
        days_360 = (
            360 * (end.year - start.year)
            + 30 * (end.month - start.month)
            + (d2 - d1)
        )
        return days_360 / 360.0
    if convention == DayCountConvention.ACT_ACT:
        # ISDA Actual/Actual split across calendar years
        if start.year == end.year:
            denom = 366.0 if calendar.isleap(start.year) else 365.0
            return (end - start).days / denom
        total = 0.0
        cur = start
        while cur.year < end.year:
            next_jan1 = date(cur.year + 1, 1, 1)
            denom = 366.0 if calendar.isleap(cur.year) else 365.0
            total += (next_jan1 - cur).days / denom
            cur = next_jan1
        denom = 366.0 if calendar.isleap(end.year) else 365.0
        total += (end - cur).days / denom
        return total

    raise ValueError(f"Unsupported day count convention: {convention}")


def generate_coupon_dates(bond: BondSpec) -> List[date]:
    """Generate backward-aligned schedule of coupon payment dates after issue_date."""
    if bond.frequency == 0:
        return [bond.maturity_date]

    step_months = 12 // bond.frequency
    dates_rev: List[date] = [bond.maturity_date]
    k = 1
    while True:
        prev_d = _add_months(bond.maturity_date, -k * step_months)
        if prev_d <= bond.issue_date:
            break
        dates_rev.append(prev_d)
        k += 1
    dates_rev.reverse()
    return dates_rev


def generate_cashflows(
    bond: BondSpec,
    val_date: date,
    horizon_date: date | None = None,
    redemption_price: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, date | None, date | None]:
    """Build future cash-flow times (in years) and amounts from val_date.

    Returns:
        times: 1D float64 array of year fractions from val_date (> 0)
        amounts: 1D float64 array of cash-flow amounts
        prev_coupon_date: previous coupon boundary on or before val_date
        next_coupon_date: next coupon boundary strictly after val_date
    """
    end_date = horizon_date if horizon_date is not None else bond.maturity_date
    final_principal = redemption_price if redemption_price is not None else bond.face_value

    if val_date >= end_date:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), None, None

    if bond.frequency == 0:
        t = year_fraction(val_date, end_date, bond.day_count)
        return (
            np.array([t], dtype=np.float64),
            np.array([final_principal], dtype=np.float64),
            bond.issue_date,
            end_date,
        )

    sched = generate_coupon_dates(bond)
    coupon_amt = bond.face_value * (bond.coupon_rate / bond.frequency)

    # Identify enclosing coupon period for accrued interest
    prev_cpn = bond.issue_date
    next_cpn = bond.maturity_date
    for d in sched:
        if d <= val_date:
            prev_cpn = d
        else:
            next_cpn = d
            break

    future_dates = [d for d in sched if val_date < d <= end_date]
    if not future_dates or future_dates[-1] < end_date:
        future_dates.append(end_date)

    times = np.array(
        [year_fraction(val_date, d, bond.day_count) for d in future_dates],
        dtype=np.float64,
    )
    amounts = np.full(len(future_dates), coupon_amt, dtype=np.float64)

    # Adjust final stub coupon if truncated at call_date
    if horizon_date is not None and horizon_date < bond.maturity_date:
        stub_start = future_dates[-2] if len(future_dates) >= 2 else prev_cpn
        full_period = max(year_fraction(stub_start, next_cpn, bond.day_count), 1e-9)
        stub_period = year_fraction(stub_start, end_date, bond.day_count)
        amounts[-1] = coupon_amt * min(stub_period / full_period, 1.0) + final_principal
    else:
        amounts[-1] += final_principal

    return times, amounts, prev_cpn, next_cpn


def accrued_interest(bond: BondSpec, val_date: date) -> float:
    """Compute accrued interest in currency units of face_value."""
    if bond.frequency == 0 or val_date <= bond.issue_date or val_date >= bond.maturity_date:
        return 0.0

    sched = generate_coupon_dates(bond)
    prev_cpn = bond.issue_date
    next_cpn = bond.maturity_date
    for d in sched:
        if d <= val_date:
            prev_cpn = d
        else:
            next_cpn = d
            break

    denom = year_fraction(prev_cpn, next_cpn, bond.day_count)
    if denom <= 0.0:
        return 0.0
    accrued_frac = year_fraction(prev_cpn, val_date, bond.day_count) / denom
    coupon_amt = bond.face_value * (bond.coupon_rate / bond.frequency)
    return float(coupon_amt * np.clip(accrued_frac, 0.0, 1.0))


def _price_and_risk_from_cashflows(
    times: np.ndarray,
    amounts: np.ndarray,
    ytm: float,
    frequency: int,
    face_value: float,
) -> Tuple[float, float, float, float, float]:
    """Compute (dirty_price, macaulay_dur, mod_dur, dv01, convexity) from cash flows."""
    if len(times) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    f = float(frequency if frequency > 0 else 2)  # semi-annual convention for zero-coupon YTM
    base = 1.0 + ytm / f
    if base <= 1e-9:
        raise ValueError(f"Yield {ytm:.6f} produces non-positive compounding factor")

    exponents = -f * times
    discounts = np.power(base, exponents)
    pvs = amounts * discounts
    dirty = float(np.sum(pvs))
    if dirty <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # Exact derivatives wrt ytm:
    # d/dy (1 + y/f)^(-f*t) = -t * (1 + y/f)^(-f*t - 1)
    # d^2/dy^2 (1 + y/f)^(-f*t) = t * (t + 1/f) * (1 + y/f)^(-f*t - 2)
    mac_dur = float(np.sum(times * pvs) / dirty)
    mod_dur = mac_dur / base
    dv01 = dirty * mod_dur * 1e-4  # price change per 1 bp parallel yield shift
    convexity = float(np.sum(pvs * times * (times + 1.0 / f)) / (dirty * base * base))
    return dirty, mac_dur, mod_dur, dv01, convexity


def price_bond(
    bond: BondSpec,
    val_date: date,
    ytm: float,
) -> Tuple[float, float, float, float, float, float, float]:
    """Price bond given annualized YTM.

    For callable bonds, evaluates both yield-to-maturity and yield-to-call and
    applies the callable ceiling (min dirty price), preserving call-cap invariance.

    Returns:
        (dirty_price, clean_price, accrued, mac_dur, mod_dur, dv01, convexity)
    """
    acc = accrued_interest(bond, val_date)
    times_mat, cf_mat, _, _ = generate_cashflows(bond, val_date)
    res_mat = _price_and_risk_from_cashflows(
        times_mat, cf_mat, ytm, bond.frequency, bond.face_value
    )

    chosen = res_mat
    if bond.is_callable and bond.call_date is not None and bond.call_date > val_date:
        times_call, cf_call, _, _ = generate_cashflows(
            bond,
            val_date,
            horizon_date=bond.call_date,
            redemption_price=bond.call_price,
        )
        res_call = _price_and_risk_from_cashflows(
            times_call, cf_call, ytm, bond.frequency, bond.face_value
        )
        if res_call[0] < res_mat[0]:
            chosen = res_call

    dirty, mac_dur, mod_dur, dv01, convexity = chosen
    clean = max(0.0, dirty - acc)
    return dirty, clean, acc, mac_dur, mod_dur, dv01, convexity


def yield_from_dirty_price(bond: BondSpec, val_date: date, target_dirty_price: float) -> float:
    """Invert dirty price to annualized Yield-to-Maturity via bracketed Brent solver."""
    if target_dirty_price <= 0.0:
        raise ValueError("target_dirty_price must be strictly positive")

    times, amounts, _, _ = generate_cashflows(bond, val_date)
    if len(times) == 0:
        raise ValueError("Cannot compute yield on or after maturity date")

    f = float(bond.frequency if bond.frequency > 0 else 2)
    low = -0.95 * f
    high = 5.0

    def obj(y: float) -> float:
        p, _, _, _, _ = _price_and_risk_from_cashflows(
            times, amounts, y, bond.frequency, bond.face_value
        )
        return p - target_dirty_price

    # Expand upper bracket if needed for deeply distressed prices
    while obj(high) > 0.0 and high < 50.0:
        high *= 2.0

    return float(brentq(obj, low, high, xtol=1e-12, rtol=1e-12, maxiter=200))
