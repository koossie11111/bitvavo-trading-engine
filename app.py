"""FastAPI dashboard & API with server-side session auth, brute-force protection and CSRF."""
from collections import defaultdict, deque
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from engine import TradingEngine

app = FastAPI(title="Bitvavo Trading Engine")
engine = TradingEngine()

# ---------- security configuration ----------
MAX_FAILED_ATTEMPTS = 5
WINDOW_SECONDS = 900  # 15 minutes
LOCKOUT_SECONDS = 900  # 15 minutes
SESSION_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days

_failed_attempts: dict[str, deque[float]] = defaultdict(deque)
_locked_until: dict[str, float] = {}


def _get_password() -> str:
    return os.getenv("DASHBOARD_PASSWORD", "").strip()


def _get_signing_key() -> bytes:
    secret = os.getenv("SESSION_SECRET", "").strip()
    if secret:
        return secret.encode("utf-8")
    pwd = _get_password()
    if pwd:
        return hashlib.sha256(f"trading-engine-session::{pwd}".encode("utf-8")).digest()
    return secrets.token_bytes(32)


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _is_locked(ip: str) -> bool:
    until = _locked_until.get(ip, 0.0)
    if until > time.time():
        return True
    if until:
        _locked_until.pop(ip, None)
    return False


def _record_failed_login(ip: str) -> None:
    now = time.time()
    q = _failed_attempts[ip]
    while q and now - q[0] > WINDOW_SECONDS:
        q.popleft()
    q.append(now)
    if len(q) >= MAX_FAILED_ATTEMPTS:
        _locked_until[ip] = now + LOCKOUT_SECONDS
        q.clear()


def _clear_failed_login(ip: str) -> None:
    _failed_attempts.pop(ip, None)
    _locked_until.pop(ip, None)


def _sign_token(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    sig = hmac.new(_get_signing_key(), raw, hashlib.sha256).hexdigest()
    return f"{raw.hex()}.{sig}"


def _verify_token(token: str | None) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    hex_part, sig = token.rsplit(".", 1)
    try:
        raw = bytes.fromhex(hex_part)
    except ValueError:
        return None
    expected_sig = hmac.new(_get_signing_key(), raw, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    if int(data.get("exp", 0)) < int(time.time()):
        return None
    return data


def _current_session(request: Request) -> dict[str, Any] | None:
    cookie = request.cookies.get("bte_session")
    data = _verify_token(cookie)
    if not data or not data.get("auth"):
        return None
    return data


def _require_auth(request: Request) -> dict[str, Any]:
    if not _get_password():
        raise HTTPException(
            status_code=503,
            detail="DASHBOARD_PASSWORD is nog niet ingesteld in Railway.",
        )
    sess = _current_session(request)
    if not sess:
        raise HTTPException(status_code=401, detail="Niet ingelogd.")
    return sess


def _require_csrf(request: Request, sess: dict[str, Any]) -> None:
    csrf_header = request.headers.get("x-csrf-token", "")
    expected_csrf = sess.get("csrf", "")
    if not csrf_header or not expected_csrf or not hmac.compare_digest(csrf_header, expected_csrf):
        raise HTTPException(status_code=403, detail="Ongeldig of ontbrekend CSRF-token.")


# ---------- models ----------
class LoginRequest(BaseModel):
    password: str


class MarketRequest(BaseModel):
    market: str


# ---------- login HTML ----------
LOGIN_HTML = """<!doctype html>
<html lang="nl">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Inloggen — Bitvavo Trading Engine</title>
  <style>
    body {
      margin: 0; min-height: 100vh; display: grid; place-items: center;
      background: #0d1117; color: #e6edf3; font-family: system-ui, -apple-system, sans-serif;
    }
    .card {
      width: 100%; max-width: 380px; background: #161b22; border: 1px solid #30363d;
      border-radius: 12px; padding: 28px; box-shadow: 0 12px 32px rgba(0,0,0,0.45);
    }
    h1 { margin: 0 0 8px; font-size: 1.25rem; }
    p { margin: 0 0 20px; color: #8b949e; font-size: 0.9rem; }
    input {
      width: 100%; box-sizing: border-box; padding: 11px 12px; border-radius: 8px;
      border: 1px solid #30363d; background: #0d1117; color: #e6edf3; font-size: 1rem;
      margin-bottom: 14px;
    }
    button {
      width: 100%; padding: 11px 14px; border: 0; border-radius: 8px;
      background: #238636; color: #fff; font-weight: 600; font-size: 1rem; cursor: pointer;
    }
    button:hover { background: #2ea043; }
    .err {
      margin-top: 12px; color: #f85149; font-size: 0.88rem; min-height: 1.2em;
    }
  </style>
</head>
<body>
  <form class="card" id="loginForm">
    <h1>Bitvavo Trading Engine</h1>
    <p>Voer je dashboard-wachtwoord in om verder te gaan.</p>
    <input type="password" id="pwd" name="password" placeholder="Wachtwoord" autocomplete="current-password" required />
    <button type="submit">Inloggen</button>
    <div class="err" id="errMsg"></div>
  </form>
  <script>
    document.getElementById("loginForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const err = document.getElementById("errMsg");
      err.textContent = "";
      const password = document.getElementById("pwd").value;
      try {
        const res = await fetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ password })
        });
        const data = await res.json();
        if (!res.ok) {
          err.textContent = data.detail || "Inloggen mislukt.";
          return;
        }
        if (data.csrf_token) {
          sessionStorage.setItem("bte_csrf", data.csrf_token);
        }
        window.location.reload();
      } catch {
        err.textContent = "Netwerkfout bij inloggen.";
      }
    });
  </script>
</body>
</html>
"""


# ---------- health & auth routes ----------
@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.post("/api/auth/login")
def login(payload: LoginRequest, request: Request, response: Response):
    ip = _client_ip(request)
    if _is_locked(ip):
        raise HTTPException(
            status_code=429,
            detail="Te veel mislukte pogingen. Probeer het over 15 minuten opnieuw.",
        )

    configured = _get_password()
    if not configured:
        raise HTTPException(
            status_code=503,
            detail="DASHBOARD_PASSWORD is nog niet ingesteld in Railway.",
        )

    # Kleine vaste vertraging bij fout wachtwoord om brute-force verder te vertragen
    if not hmac.compare_digest(payload.password or "", configured):
        _record_failed_login(ip)
        time.sleep(0.4)
        raise HTTPException(status_code=401, detail="Ongeldig wachtwoord.")

    _clear_failed_login(ip)
    csrf_token = secrets.token_hex(24)
    exp = int(time.time()) + SESSION_TTL_SECONDS
    token = _sign_token({"auth": True, "csrf": csrf_token, "exp": exp})

    is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie(
        key="bte_session",
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        secure=is_https,
        samesite="strict",
        path="/",
    )
    return {"ok": True, "csrf_token": csrf_token}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    sess = _current_session(request)
    if sess:
        _require_csrf(request, sess)
    response.delete_cookie(key="bte_session", path="/")
    return {"ok": True}


# ---------- protected dashboard & API routes ----------
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    if not _get_password():
        return HTMLResponse(
            "<h2>DASHBOARD_PASSWORD ontbreekt</h2><p>Stel DASHBOARD_PASSWORD in bij de Railway-variabelen.</p>",
            status_code=503,
        )
    if not _current_session(request):
        return HTMLResponse(LOGIN_HTML, status_code=200)

    # Als je een eigen index.html in het repo hebt staan, geef die dan hier terug:
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h1>Bitvavo Trading Engine ingelogd</h1>")


@app.get("/api/status")
def status(request: Request):
    sess = _require_auth(request)
    data = engine.status()
    data["csrf_token"] = sess.get("csrf", "")
    return data


@app.post("/api/scan")
def scan(request: Request):
    sess = _require_auth(request)
    _require_csrf(request, sess)
    return engine.scan()


@app.post("/api/buy")
def manual_buy(payload: MarketRequest, request: Request):
    sess = _require_auth(request)
    _require_csrf(request, sess)
    try:
        return engine.manual_buy(payload.market)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/sell")
def manual_sell(payload: MarketRequest, request: Request):
    sess = _require_auth(request)
    _require_csrf(request, sess)
    try:
        return engine.manual_sell(payload.market)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/ai/propose")
def propose_ai(request: Request):
    sess = _require_auth(request)
    _require_csrf(request, sess)
    try:
        return engine.propose_ai_improvement()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/strategies/{version}/approve")
def approve_strategy(version: int, request: Request):
    sess = _require_auth(request)
    _require_csrf(request, sess)
    ok = engine.approve(version)
    if not ok:
        raise HTTPException(status_code=404, detail="Strategie niet gevonden.")
    return {"ok": True, "version": version}
