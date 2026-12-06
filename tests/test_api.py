"""Tests for the Vercel Python WSGI entrypoint and API handlers."""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.index import app as wsgi_app
from yubi_valuation.web_api import handle_benchmark, handle_health, handle_value


def _call_wsgi(method: str, path: str, query: str = "", body_dict: dict | None = None):
    raw = json.dumps(body_dict).encode("utf-8") if body_dict is not None else b""
    captured = {}

    def start_response(status, headers):
        captured["status"] = status
        captured["headers"] = dict(headers)

    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "QUERY_STRING": query,
        "CONTENT_LENGTH": str(len(raw)),
        "wsgi.input": io.BytesIO(raw),
    }
    body = b"".join(wsgi_app(environ, start_response))
    return captured["status"], json.loads(body.decode("utf-8"))


class TestVercelAPI(unittest.TestCase):
    def test_health_endpoint(self) -> None:
        res = handle_health()
        self.assertEqual(res["status"], "ok")
        self.assertIn("10Y", res["sovereign_curve_pct"])

    def test_value_endpoint(self) -> None:
        res = handle_value(
            {
                "rating": "BBB",
                "sector": "NBFC",
                "seniority": "SENIOR_UNSECURED",
                "tenor_years": 5.0,
                "coupon_pct": 8.25,
                "frequency": 2,
                "day_count": "ACT/365",
                "issue_size_mm": 120.0,
                "days_since_last_trade": 45.0,
                "is_callable": False,
            }
        )
        self.assertGreater(res["dirty_price"], 0.0)
        self.assertGreater(res["point_spread_bps"], 0.0)
        self.assertIn("90", res["intervals"])
        iv90 = res["intervals"]["90"]
        self.assertLessEqual(iv90["price_lower"], res["dirty_price"])
        self.assertGreaterEqual(iv90["price_upper"], res["dirty_price"])

    def test_benchmark_endpoint(self) -> None:
        res = handle_benchmark({"n_bonds": ["200"], "shock": ["1.0"], "seed": ["42"]})
        self.assertEqual(res["n_train"] + res["n_test"], 200)
        self.assertIn("calibration", res)
        self.assertIn("sovereign_curve_pct", res)

    def test_wsgi_routing(self) -> None:
        s1, b1 = _call_wsgi("GET", "/api/health")
        self.assertTrue(s1.startswith("200"))
        self.assertEqual(b1["status"], "ok")

        s2, b2 = _call_wsgi("POST", "/api/value", body_dict={"rating": "A", "tenor_years": 4.0})
        self.assertTrue(s2.startswith("200"))
        self.assertGreater(b2["dirty_price"], 0.0)

        s3, b3 = _call_wsgi("GET", "/api/benchmark", query="n_bonds=200&shock=1.0")
        self.assertTrue(s3.startswith("200"))
        self.assertEqual(b3["n_train"] + b3["n_test"], 200)


if __name__ == "__main__":
    unittest.main()
