"""ASGI webapplicatie voor de Bitvavo Trading Engine (geschikt voor uvicorn)."""
import json
import os
from urllib.parse import parse_qs, unquote
from engine import TradingEngine

engine = TradingEngine()
engine.start_scheduler()


def _render_index():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    tpl_path = os.path.join(base_dir, "templates", "index.html")
    if os.path.exists(tpl_path):
        with open(tpl_path, "r", encoding="utf-8") as f:
            return f.read().encode("utf-8"), "text/html; charset=utf-8", 200
    return b"<h1>Bitvavo Trading Engine</h1><p>index.html niet gevonden.</p>", "text/html; charset=utf-8", 200


async def _read_body(receive):
    chunks = []
    while True:
        event = await receive()
        if event.get("type") == "http.request":
            body = event.get("body", b"")
            if body:
                chunks.append(body)
            if not event.get("more_body", False):
                break
        elif event.get("type") == "http.disconnect":
            break
    return b"".join(chunks)


async def _send_json(send, payload, status=200):
    raw = json.dumps(payload, default=str).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json; charset=utf-8"),
            (b"content-length", str(len(raw)).encode("ascii")),
        ],
    })
    await send({
        "type": "http.response.body",
        "body": raw,
        "more_body": False,
    })


async def _send_raw(send, raw_bytes, content_type, status=200):
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", content_type.encode("utf-8")),
            (b"content-length", str(len(raw_bytes)).encode("ascii")),
        ],
    })
    await send({
        "type": "http.response.body",
        "body": raw_bytes,
        "more_body": False,
    })


async def app(scope, receive, send):
    if scope.get("type") != "http":
        return

    method = (scope.get("method") or "GET").upper()
    path = unquote(scope.get("path") or "/")
    query_params = {
        k: v[0]
        for k, v in parse_qs((scope.get("query_string") or b"").decode("latin-1")).items()
        if v
    }
    headers = {
        (k.decode("latin-1").lower()): v.decode("latin-1")
        for k, v in (scope.get("headers") or [])
    }

    body_bytes = await _read_body(receive) if method in ("POST", "PUT", "PATCH") else b""
    body_json = {}
    if body_bytes:
        try:
            body_json = json.loads(body_bytes.decode("utf-8"))
        except Exception:
            body_json = {}

    if method == "GET" and path == "/":
        html_bytes, ctype, code = _render_index()
        await _send_raw(send, html_bytes, ctype, code)
        return

    if method == "GET" and path in ("/api/health", "/healthz"):
        await _send_json(send, {"ok": True, "mode": engine.mode, "active_version": engine.active_strategy()[0]})
        return

    if method == "GET" and path == "/api/status":
        await _send_json(send, engine.status())
        return

    if method == "GET" and path == "/api/coach-snapshot":
        required_token = os.getenv("COACH_API_TOKEN", "").strip()
        if required_token:
            provided = headers.get("x-coach-token") or query_params.get("token", "")
            if provided != required_token:
                await _send_json(send, {"error": "unauthorized"}, status=401)
                return
        force_now = str(query_params.get("now", "")).lower() in ("1", "true", "yes")
        snap = engine.build_morning_snapshot() if force_now else engine.get_coach_snapshot(refresh_if_missing=True)
        await _send_json(send, snap)
        return

    if method == "POST" and path == "/api/scan":
        started = engine.start_background_scan(source="manual")
        await _send_json(send, {"ok": True, "started": started, "is_scanning": engine.is_scanning})
        return

    if method == "POST" and path == "/api/news/refresh":
        engine.refresh_news(force=True)
        await _send_json(send, {"ok": True, "news": engine.get_news_overview()})
        return

    if method == "POST" and path == "/api/ai/propose":
        try:
            res = engine.propose_ai_improvement()
            await _send_json(send, {"ok": True, **res})
        except Exception as e:
            await _send_json(send, {"ok": False, "error": str(e)}, status=400)
        return

    if method == "POST" and path == "/api/factory/run":
        iters = int(body_json.get("iterations", 250))
        res = engine.run_idea_factory(iterations=iters, promote_best=True)
        await _send_json(send, {"ok": True, **res})
        return

    if method == "POST" and path == "/api/strategy/approve":
        version = int(body_json.get("version", 0))
        if not version or not engine.approve(version):
            await _send_json(send, {"ok": False, "error": "Ongeldige strategieversie"}, status=400)
            return
        await _send_json(send, {"ok": True, "active_version": version})
        return

    if method == "POST" and path == "/api/strategy/switch":
        version = body_json.get("version")
        use_best = bool(body_json.get("use_best_candidate", False))
        try:
            res = engine.switch_strategy(version=int(version) if version else None, use_best_candidate=use_best)
            await _send_json(send, {"ok": True, **res})
        except Exception as e:
            await _send_json(send, {"ok": False, "error": str(e)}, status=400)
        return

    if method == "POST" and path == "/api/trade/buy":
        market = body_json.get("market", "")
        try:
            res = engine.manual_buy(market)
            await _send_json(send, {"ok": True, **res})
        except Exception as e:
            await _send_json(send, {"ok": False, "error": str(e)}, status=400)
        return

    if method == "POST" and path == "/api/trade/sell":
        market = body_json.get("market", "")
        try:
            res = engine.manual_sell(market)
            await _send_json(send, {"ok": True, **res})
        except Exception as e:
            await _send_json(send, {"ok": False, "error": str(e)}, status=400)
        return

    await _send_json(send, {"error": "not found", "path": path}, status=404)
