from contextlib import asynccontextmanager
import hashlib
import hmac
import os
from pathlib import Path
from fastapi import Cookie, Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from engine import TradingEngine

engine = TradingEngine()
TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "index.html"
DASHBOARD_PASSWORD = os.getenv("DASHBOARD_PASSWORD", "").strip()
SESSION_SECRET = os.getenv("SESSION_SECRET", DASHBOARD_PASSWORD or "bitvavo-secret").strip()
API_TOKEN = os.getenv("API_TOKEN", "").strip()


def _session_token() -> str:
    return hmac.new(
        SESSION_SECRET.encode("utf-8"),
        f"auth:{DASHBOARD_PASSWORD}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _is_authenticated(session_cookie: str | None, x_api_key: str) -> bool:
    if not DASHBOARD_PASSWORD and not API_TOKEN:
        return True
    if session_cookie and DASHBOARD_PASSWORD and hmac.compare_digest(session_cookie, _session_token()):
        return True
    valid_tokens = [t for t in (API_TOKEN, DASHBOARD_PASSWORD) if t]
    if x_api_key and any(hmac.compare_digest(x_api_key, t) for t in valid_tokens):
        return True
    return False


def require_auth(
    bv_session: str | None = Cookie(default=None),
    x_api_key: str = Header(default=""),
):
    if not _is_authenticated(bv_session, x_api_key):
        raise HTTPException(status_code=401, detail="Niet ingelogd of ongeldige sleutel")


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.start_scheduler()
    try:
        yield
    finally:
        engine.stop_scheduler()


app = FastAPI(title="Bitvavo Trading Engine", lifespan=lifespan)


class LoginPayload(BaseModel):
    password: str


class MarketPayload(BaseModel):
    market: str


class VersionPayload(BaseModel):
    version: int


class SwitchStrategyPayload(BaseModel):
    version: int | None = None
    best_candidate: bool = False


class IdeaFactoryPayload(BaseModel):
    iterations: int = 120
    promote_best: bool = True


LOGIN_HTML = """<!doctype html>
<html lang="nl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Login · Bitvavo Trading Engine</title>
<style>
body{margin:0;background:#0b111e;color:#e5e7eb;font-family:system-ui,sans-serif;display:flex;align-items:center;justify-content:center;min-height:100vh}
.box{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:24px;width:320px;box-shadow:0 10px 30px rgba(0,0,0,.4)}
h2{margin:0 0 14px;font-size:18px}
input{width:100%;box-sizing:border-box;padding:10px 12px;border-radius:8px;border:1px solid #374151;background:#0f172a;color:#fff;margin-bottom:12px}
button{width:100%;padding:10px;border:0;border-radius:8px;background:#2563eb;color:#fff;font-weight:600;cursor:pointer}
.err{color:#f87171;font-size:13px;margin-bottom:10px;min-height:18px}
</style></head><body>
<div class="box">
  <h2>Bitvavo Trading Engine</h2>
  <div class="err" id="err"></div>
  <input type="password" id="pw" placeholder="Dashboard wachtwoord" required autofocus>
  <button type="button" id="btn">Inloggen</button>
</div>
<script>
async function doLogin(){
  const errEl = document.getElementById('err');
  const pw = document.getElementById('pw').value;
  errEl.textContent = '';
  const r = await fetch('/login', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({password: pw})
  });
  if(r.ok){ window.location.href = '/'; }
  else { errEl.textContent = 'Onjuist wachtwoord'; }
}
document.getElementById('btn').addEventListener('click', doLogin);
document.getElementById('pw').addEventListener('keydown', e => { if(e.key === 'Enter') doLogin(); });
</script></body></html>"""


@app.get("/healthz")
def healthz():
    return JSONResponse({"ok": True, "status": "healthy"})


@app.get("/login", response_class=HTMLResponse)
def login_page():
    if not DASHBOARD_PASSWORD:
        return RedirectResponse("/", status_code=302)
    return HTMLResponse(LOGIN_HTML)


@app.post("/login")
def login_submit(payload: LoginPayload):
    if not DASHBOARD_PASSWORD or hmac.compare_digest(payload.password.strip(), DASHBOARD_PASSWORD):
        resp = JSONResponse({"ok": True})
        resp.set_cookie("bv_session", _session_token(), httponly=True, samesite="lax", max_age=86400 * 14)
        return resp
    raise HTTPException(status_code=401, detail="Onjuist wachtwoord")


@app.get("/", response_class=HTMLResponse)
def index(bv_session: str | None = Cookie(default=None)):
    if DASHBOARD_PASSWORD and not _is_authenticated(bv_session, ""):
        return RedirectResponse("/login", status_code=302)
    if TEMPLATE_PATH.exists():
        return HTMLResponse(TEMPLATE_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Bitvavo Trading Engine</h1><p>templates/index.html ontbreekt.</p>", status_code=200)


@app.get("/api/status", dependencies=[Depends(require_auth)])
def api_status():
    data = engine.status()
    data.pop("ntfy_topic", None)
    return JSONResponse(data)


@app.get("/api/improvement-brief", dependencies=[Depends(require_auth)])
def api_improvement_brief():
    return JSONResponse(engine.build_improvement_report())


@app.post("/api/scan", dependencies=[Depends(require_auth)])
def api_scan():
    started = engine.start_background_scan(source="manual")
    return JSONResponse({"ok": True, "started": started, "scanning": engine.is_scanning})


@app.post("/api/news/refresh", dependencies=[Depends(require_auth)])
def api_news_refresh():
    engine.refresh_news(force=True)
    return JSONResponse({"ok": True, "news": engine.get_news_overview()})


@app.post("/api/buy", dependencies=[Depends(require_auth)])
def api_buy(payload: MarketPayload):
    try:
        res = engine.manual_buy(payload.market)
        return JSONResponse({"ok": True, **res})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/sell", dependencies=[Depends(require_auth)])
def api_sell(payload: MarketPayload):
    try:
        res = engine.manual_sell(payload.market)
        return JSONResponse({"ok": True, **res})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/strategy/approve", dependencies=[Depends(require_auth)])
def api_approve_strategy(payload: VersionPayload):
    ok = engine.approve(payload.version)
    if not ok:
        raise HTTPException(status_code=404, detail="Strategieversie niet gevonden")
    return JSONResponse({"ok": True, "version": payload.version})


@app.post("/api/strategy/switch", dependencies=[Depends(require_auth)])
def api_switch_strategy(payload: SwitchStrategyPayload):
    try:
        res = engine.switch_strategy(version=payload.version, use_best_candidate=payload.best_candidate)
        return JSONResponse({"ok": True, **res})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/factory/run", dependencies=[Depends(require_auth)])
def api_factory_run(payload: IdeaFactoryPayload):
    res = engine.run_idea_factory(iterations=payload.iterations, promote_best=payload.promote_best)
    return JSONResponse({"ok": True, **res})


@app.post("/api/ai/propose", dependencies=[Depends(require_auth)])
def api_ai_propose():
    try:
        res = engine.propose_ai_improvement()
        return JSONResponse({"ok": True, **res})
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
