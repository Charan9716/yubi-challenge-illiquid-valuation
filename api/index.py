"""Vercel Serverless Python API for Illiquid Asset Valuation & Conformal Calibration."""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from yubi_valuation.benchmark import run_benchmark
from yubi_valuation.pipeline import IlliquidValuationEngine
from yubi_valuation.simulator import simulate_fixed_income_market
from yubi_valuation.types import BondSpec, DayCountConvention, Seniority

# Module-level warm cache for Fluid Compute / serverless reuse (read-only fitted engine)
_WARM_CACHE: Dict[Tuple[int, float], Tuple[IlliquidValuationEngine, date, Dict[str, float]]] = {}


def _get_engine(seed: int = 42, shock: float = 1.0) -> Tuple[IlliquidValuationEngine, date, Dict[str, float]]:
    key = (seed, round(shock, 3))
    if key not in _WARM_CACHE:
        market = simulate_fixed_income_market(
            n_train=450,
            n_test=50,
            seed=seed,
            spread_shock_mult=shock,
        )
        engine = IlliquidValuationEngine(curve=market.curve).fit(
            market.train_observations,
            market.valuation_date,
            cal_fraction=0.25,
            seed=seed,
        )
        curve_pts = market.curve.curve_summary((0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0))
        _WARM_CACHE[key] = (engine, market.valuation_date, curve_pts)
    return _WARM_CACHE[key]


def handle_health() -> Dict[str, Any]:
    _, val_date, curve_pts = _get_engine()
    return {
        "status": "ok",
        "engine": "IlliquidValuationEngine",
        "valuation_date": val_date.isoformat(),
        "sovereign_curve_pct": curve_pts,
    }


def handle_benchmark(query: Dict[str, list[str]]) -> Dict[str, Any]:
    n_bonds = int(query.get("n_bonds", ["600"])[0])
    n_bonds = max(160, min(n_bonds, 1500))
    seed = int(query.get("seed", ["42"])[0])
    shock = float(query.get("shock", ["1.0"])[0])
    shock = max(0.5, min(shock, 4.0))
    report = run_benchmark(n_bonds=n_bonds, seed=seed, spread_shock_mult=shock)
    _, _, curve_pts = _get_engine(seed=seed, shock=1.0)
    payload = report.to_dict()
    payload["sovereign_curve_pct"] = curve_pts
    return payload


def handle_value(body: Dict[str, Any]) -> Dict[str, Any]:
    shock = float(body.get("shock", 1.0))
    shock = max(0.5, min(shock, 4.0))
    engine, val_date, curve_pts = _get_engine(seed=42, shock=shock)

    tenor_years = max(0.25, min(float(body.get("tenor_years", 5.0)), 30.0))
    coupon_pct = max(0.0, min(float(body.get("coupon_pct", 7.75)), 25.0))
    frequency = int(body.get("frequency", 2))
    day_count = DayCountConvention(body.get("day_count", "ACT/365"))
    seniority = Seniority(body.get("seniority", "SENIOR_UNSECURED"))
    rating = str(body.get("rating", "BBB"))
    sector = str(body.get("sector", "NBFC"))
    issuer = str(body.get("issuer", "CUSTOM_ISSUER"))
    issue_size_mm = max(5.0, min(float(body.get("issue_size_mm", 150.0)), 5000.0))
    days_stale = max(0.0, min(float(body.get("days_since_last_trade", 45.0)), 730.0))
    is_callable = bool(body.get("is_callable", False))
    call_price = float(body.get("call_price", 101.5)) if is_callable else None
    call_date = (
        val_date + timedelta(days=max(90, int(round(tenor_years * 0.6 * 365))))
        if is_callable and tenor_years > 1.0
        else None
    )
    if is_callable and call_date is None:
        is_callable = False
        call_price = None

    last_obs = body.get("last_observed_spread_bps", None)
    last_obs_val = float(last_obs) if (last_obs is not None and str(last_obs).strip() != "") else None

    bond = BondSpec(
        bond_id=str(body.get("bond_id", "YUBI_CUSTOM_01")),
        issuer=issuer,
        sector=sector,
        rating=rating,
        seniority=seniority,
        coupon_rate=coupon_pct / 100.0,
        frequency=frequency,
        day_count=day_count,
        issue_date=val_date - timedelta(days=365),
        maturity_date=val_date + timedelta(days=int(round(tenor_years * 365))),
        face_value=100.0,
        issue_size_mm=issue_size_mm,
        is_callable=is_callable,
        call_date=call_date,
        call_price=call_price,
    )

    res = engine.value_bond(
        bond=bond,
        valuation_date=val_date,
        days_since_last_trade=days_stale,
        last_observed_spread_bps=last_obs_val,
    )

    return {
        "bond_id": res.bond_id,
        "valuation_date": res.valuation_date.isoformat(),
        "liquidity_tier": res.liquidity_tier.value,
        "days_since_last_trade": round(res.days_since_last_trade, 2),
        "effective_sample_size": round(res.effective_sample_size, 2),
        "risk_free_yield_pct": round(res.risk_free_yield * 100.0, 4),
        "point_spread_bps": round(res.point_spread_bps, 2),
        "point_yield_pct": round(res.point_yield * 100.0, 4),
        "dirty_price": round(res.dirty_price, 4),
        "clean_price": round(res.clean_price, 4),
        "accrued_interest": round(res.accrued_interest, 4),
        "macaulay_duration": round(res.macaulay_duration, 4),
        "modified_duration": round(res.modified_duration, 4),
        "dv01": round(res.dv01, 5),
        "convexity": round(res.convexity, 4),
        "uncertainty_bps": {
            "total_std": round(res.spread_std_bps, 2),
            "epistemic_std": round(res.epistemic_std_bps, 2),
            "aleatoric_std": round(res.aleatoric_std_bps, 2),
            "staleness_std": round(res.staleness_std_bps, 2),
        },
        "intervals": {
            str(int(lvl * 100)): {
                "spread_lower_bps": round(iv.spread_lower_bps, 2),
                "spread_upper_bps": round(iv.spread_upper_bps, 2),
                "price_lower": round(iv.price_lower, 4),
                "price_upper": round(iv.price_upper, 4),
                "yield_lower_pct": round(iv.yield_lower * 100.0, 4),
                "yield_upper_pct": round(iv.yield_upper * 100.0, 4),
            }
            for lvl, iv in sorted(res.intervals.items())
        },
        "sovereign_curve_pct": curve_pts,
    }


class handler(BaseHTTPRequestHandler):
    """Vercel Python HTTP serverless handler."""

    def _send_json(self, status: int, data: Dict[str, Any]) -> None:
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")
        query = parse_qs(parsed.query)
        try:
            if path in ("/api/health", "/api/index", "/api"):
                self._send_json(200, handle_health())
            elif path == "/api/benchmark":
                self._send_json(200, handle_benchmark(query))
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            if path == "/api/value":
                self._send_json(200, handle_value(body))
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})
