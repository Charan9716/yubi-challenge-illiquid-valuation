"""Single-entrypoint Vercel Python WSGI application for /api/* routes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, List, Tuple
from urllib.parse import parse_qs

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from yubi_valuation.web_api import handle_benchmark, handle_health, handle_value


def app(
    environ: dict[str, Any],
    start_response: Callable[[str, List[Tuple[str, str]]], Any],
) -> Iterable[bytes]:
    """PEP 3333 WSGI entrypoint routed by Vercel Python runtime."""
    method = environ.get("REQUEST_METHOD", "GET").upper()
    path = environ.get("PATH_INFO", "/").rstrip("/") or "/"
    query = parse_qs(environ.get("QUERY_STRING", ""))

    status = "200 OK"
    try:
        if method == "GET" and path in ("/api/health", "/api/index", "/api"):
            data = handle_health()
        elif method == "GET" and path == "/api/benchmark":
            data = handle_benchmark(query)
        elif method == "POST" and path == "/api/value":
            length = int(environ.get("CONTENT_LENGTH") or 0)
            raw = environ["wsgi.input"].read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            data = handle_value(body)
        else:
            status = "404 Not Found"
            data = {"error": f"Route not found: {method} {path}"}
    except Exception as exc:
        status = "400 Bad Request"
        data = {"error": str(exc)}

    payload = json.dumps(data).encode("utf-8")
    headers = [
        ("Content-Type", "application/json; charset=utf-8"),
        ("Content-Length", str(len(payload))),
        ("Cache-Control", "no-store"),
    ]
    start_response(status, headers)
    return [payload]
