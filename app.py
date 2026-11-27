from contextlib import asynccontextmanager
import hashlib
import hmac
import math
import os
from pathlib import Path
import threading
import time

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from engine import TradingEngine
from learner import InProcessLearner

engine = TradingEngine()
TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "index.html"

API_TOKEN = os.getenv("API_TOKEN", "").strip()
DASHBOARD_PASSWORD = os.getenv("DASHBOARD_PASSWORD", "").strip()
SESSION_SECRET = os.getenv("SESSION_SECRET", "").strip()
PROTECT_READS = os.getenv("PROTECT_READS", "false").strip().lower() in ("1", "true", "yes", "on")
EXPOSE_NTFY_TOPIC = os.getenv("EXPOSE_NTFY_TOPIC", "false").strip().lower() in ("1", "true", "yes", "on")
LEARNER_ENABLED = os.getenv("LEARNER_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
LEARNER_START_DELAY_SEC = max(60, int(os.getenv("LEARNER_START_DELAY_SEC", "900")))
COOKIE_NAME = "bitvavo_session"
SESSION_TTL_SEC = 7 * 86400


def _signing_key() -> bytes:
    seed = SESSION_SECRET or API_TOKEN or DASHBOARD_PASSWORD or "bitvavo-dev-secret"
    return hashlib.sha256(f"bitvavo-session:{seed}".encode("utf-8")).digest()


def _create_session_cookie_value() -> str:
    exp = int(time.time()) + SESSION_TTL_SEC
    payload = f"ok:{exp}"
    sig = hmac.new(_signing_key(), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _valid_session_cookie(token: str | None) -> bool:
    if not token or "." not in token:
        return False
    payload, sig = token.rsplit(".", 1)
    expected = hmac.new(_signing_key(), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return False
    parts = payload.split(":")
    if len(parts) != 2 or parts[0] != "ok":
        return False
    try:
        exp = int(parts[1])
    except ValueError:
        return False
    return exp > int(time.time())


def _is_authenticated(request: Request, x_api_key: str = "") -> bool:
    # Als er geen DASHBOARD_PASSWORD en geen API_TOKEN is ingesteld:
    # in live-mode blokkeren we acties zonder auth voor veiligheid.
    if not DASHBOARD_PASSWORD and not API_TOKEN:
        return engine.mode != "live"

    cookie_val = request.cookies.get(COOKIE_NAME)
    if DASHBOARD_PASSWORD and _valid_session_cookie(cookie_val):
        return True

    if API_TOKEN and x_api_key and hmac.compare_digest(x_api_key, API_TOKEN):
        return True

    # Als alleen API_TOKEN is gezet en geen DASHBOARD_PASSWORD, staat een geldige cookie ook toe
    if API_TOKEN and not DASHBOARD_PASSWORD and _valid_session_cookie(cookie_val):
        return True

    return False


def _enforce_auth(request: Request, x_api_key: str = ""):
    if not DASHBOARD_PASSWORD and not API_TOKEN and engine.mode == "live":
        raise HTTPException(status_code=503, detail="Stel DASHBOARD_PASSWORD of API_TOKEN in voor live-mode")
    if not _is_authenticated(request, x_api_key=x_api_key):
        raise HTTPException(status_code=401, detail="Niet ingelogd of ongeldige API-sleutel")


def require_token(request: Request, x_api_key: str = Header(default="")):
    _enforce_auth(request, x_api_key=x_api_key)


def require_token_reads(request: Request, x_api_key: str = Header(default="")):
    if PROTECT_READS:
        _enforce_auth(request, x_api_key=x_api_key)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.start_scheduler()
    if LEARNER_ENABLED:
        engine.learner_enabled = True
        threading.Thread(
            target=InProcessLearner(engine).loop,
            kwargs={"stop_event": engine._stop_event, "initial_delay": LEARNER_START_DELAY_SEC},
            daemon=True,
        ).start()
    try:
        yield
    finally:
        engine.stop_scheduler()


def _json_safe(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_json_safe(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            return _json_safe(o.item())
        except Exception:
            return str(o)
    return o


class SafeJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return super().render(_json_safe(content))


app = FastAPI(title="Bitvavo Trading Engine", lifespan=lifespan, default_response_class=SafeJSONResponse)


class LoginPayload(BaseModel):
    password: str = ""
    api_key: str = ""


class MarketPayload(BaseModel):
    market: str


class VersionPayload(BaseModel):
    version: int


class SwitchStrategyPayload(BaseModel):
    version: int | None = None
    best_candidate: bool = False
    force: bool = False


class IdeaFactoryPayload(BaseModel):
    iterations: int = 120
    promote_best: bool = True


@app.get("/healthz")
def healthz():
    return {"status": "ok", "mode": engine.mode}


@app.get("/api/auth/status")
def api_auth_status(request: Request, x_api_key: str = Header(default="")):
    return {
        "authenticated": _is_authenticated(request, x_api_key=x_api_key),
        "password_required": bool(DASHBOARD_PASSWORD),
        "api_token_required": bool(API_TOKEN),
        "protect_reads": PROTECT_READS,
        "mode": engine.mode,
    }


@app.post("/api/login")
def api_login(payload: LoginPayload, response: Response):
    pwd = (payload.password or "").strip()
    key = (payload.api_key or "").strip()

    pwd_ok = bool(DASHBOARD_PASSWORD and pwd and hmac.compare_digest(pwd, DASHBOARD_PASSWORD))
    key_ok = bool(API_TOKEN and key and hmac.compare_digest(key, API_TOKEN))

    if not pwd_ok and not key_ok:
        raise HTTPException(status_code=401, detail="Onjuist wachtwoord of API-sleutel")

    cookie_val = _create_session_cookie_value()
    is_https = os.getenv("RAILWAY_ENVIRONMENT") is not None or bool(os.getenv("HTTPS_ONLY", ""))
    response.set_cookie(
        key=COOKIE_NAME,
        value=cookie_val,
        max_age=SESSION_TTL_SEC,
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
    )
    return {"authenticated": True, "message": "Ingelogd"}


@app.post("/api/logout")
def api_logout(response: Response):
    response.delete_cookie(key=COOKIE_NAME, path="/")
    return {"authenticated": False}


@app.get("/api/status", dependencies=[Depends(require_token_reads)])
def api_status():
    data = engine.status()
    if not EXPOSE_NTFY_TOPIC:
        data.pop("ntfy_topic", None)
    return SafeJSONResponse(data)


@app.get("/api/improvement-brief", dependencies=[Depends(require_token_reads)])
def api_improvement_brief():
    return SafeJSONResponse(engine.build_improvement_report())


@app.post("/api/strategy/switch", dependencies=[Depends(require_token)])
def api_strategy_switch(payload: SwitchStrategyPayload):
    try:
        return engine.switch_strategy(
            version=payload.version,
            use_best_candidate=payload.best_candidate,
            force=payload.force,
        )
    except ValueError as e:
        engine._say(f"Strategiewissel geweigerd: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/strategy/validate", dependencies=[Depends(require_token)])
def api_strategy_validate(payload: VersionPayload):
    try:
        return engine.validate_version(payload.version)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/entries/resume", dependencies=[Depends(require_token)])
def api_entries_resume():
    return engine.resume_entries()


@app.post("/api/kill", dependencies=[Depends(require_token)])
def api_kill():
    return engine.kill_switch(reason="dashboard")


@app.post("/api/kill/release", dependencies=[Depends(require_token)])
def api_kill_release():
    return engine.release_kill_switch()


@app.post("/api/scan", dependencies=[Depends(require_token)])
def api_scan():
    started = engine.start_background_scan(source="manual")
    return {"started": started, "is_scanning": engine.is_scanning}


@app.post("/api/news/refresh", dependencies=[Depends(require_token)])
def api_news_refresh():
    engine.refresh_news(force=True)
    return {"ok": True}


@app.post("/api/buy", dependencies=[Depends(require_token)])
def api_buy(payload: MarketPayload):
    try:
        return engine.manual_buy(payload.market)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/sell", dependencies=[Depends(require_token)])
def api_sell(payload: MarketPayload):
    try:
        return engine.manual_sell(payload.market)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/ai/propose", dependencies=[Depends(require_token)])
def api_ai_propose():
    try:
        return engine.propose_ai_improvement()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/strategy/approve", dependencies=[Depends(require_token)])
def api_strategy_approve(payload: VersionPayload):
    ok = engine.approve(payload.version)
    if not ok:
        raise HTTPException(status_code=404, detail="Strategieversie niet gevonden")
    return {"approved": True, "version": payload.version}


@app.post("/api/factory/run", dependencies=[Depends(require_token)])
def api_factory_run(payload: IdeaFactoryPayload):
    try:
        return engine.run_idea_factory(iterations=payload.iterations, promote_best=payload.promote_best)
    except Exception as e:
        engine._say(f"Idea Factory fout: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/", response_class=HTMLResponse)
def index():
    if TEMPLATE_PATH.exists():
        return TEMPLATE_PATH.read_text(encoding="utf-8")
    return "<h1>Bitvavo Trading Engine</h1><p>Plaats templates/index.html om het volledige dashboard te laden.</p>"


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
