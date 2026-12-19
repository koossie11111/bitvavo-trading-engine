from collections import defaultdict, deque
from contextlib import asynccontextmanager
import hashlib
import hmac
import math
import os
from pathlib import Path
import threading
import time
import traceback

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from engine import TradingEngine
from friday_desk import FridayDesk

engine = TradingEngine()
desk = FridayDesk(engine)
if hasattr(engine, "attach_friday_desk"):
    engine.attach_friday_desk(desk)

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "index.html"

API_TOKEN = os.getenv("API_TOKEN", "").strip()
DASHBOARD_PASSWORD = os.getenv("DASHBOARD_PASSWORD", "").strip()
SESSION_SECRET = os.getenv("SESSION_SECRET", "").strip()
TRUSTED_PROXY_HOPS = max(0, int(os.getenv("TRUSTED_PROXY_HOPS", "1")))
ALLOW_UNPROTECTED_READS = os.getenv("ALLOW_UNPROTECTED_READS", "false").strip().lower() in ("1", "true", "yes", "on")
PROTECT_READS = (
    os.getenv("PROTECT_READS", "true").strip().lower() in ("1", "true", "yes", "on")
    and not ALLOW_UNPROTECTED_READS
)
EXPOSE_NTFY_TOPIC = os.getenv("EXPOSE_NTFY_TOPIC", "false").strip().lower() in ("1", "true", "yes", "on")
IS_PROD = os.getenv("RAILWAY_ENVIRONMENT") is not None or os.getenv("ENV", "").strip().lower() in ("prod", "production")

COOKIE_NAME = "bitvavo_session"
SESSION_TTL_SEC = 7 * 86400

_RATE_LOCK = threading.Lock()
_LOGIN_FAILURES: dict[str, deque[float]] = defaultdict(deque)
_MUTATE_ATTEMPTS: dict[str, deque[float]] = defaultdict(deque)


def _validate_security_config() -> None:
    if not DASHBOARD_PASSWORD and not API_TOKEN:
        raise RuntimeError(
            "Startup geweigerd: stel DASHBOARD_PASSWORD of API_TOKEN in (fail-closed)."
        )
    if DASHBOARD_PASSWORD:
        if not SESSION_SECRET:
            raise RuntimeError(
                "Startup geweigerd: stel SESSION_SECRET in wanneer DASHBOARD_PASSWORD is ingesteld."
            )
        if hmac.compare_digest(SESSION_SECRET, DASHBOARD_PASSWORD):
            raise RuntimeError(
                "Startup geweigerd: SESSION_SECRET mag niet gelijk zijn aan DASHBOARD_PASSWORD."
            )
    if API_TOKEN and SESSION_SECRET and hmac.compare_digest(SESSION_SECRET, API_TOKEN):
        raise RuntimeError(
            "Startup geweigerd: SESSION_SECRET mag niet gelijk zijn aan API_TOKEN."
        )


_validate_security_config()


def _client_ip(request: Request) -> str:
    if TRUSTED_PROXY_HOPS > 0:
        xff_raw = request.headers.get("x-forwarded-for") or ""
        parts = [p.strip() for p in xff_raw.split(",") if p.strip()]
        if len(parts) >= TRUSTED_PROXY_HOPS:
            return parts[-TRUSTED_PROXY_HOPS]
    if request.client and request.client.host:
        return request.client.host.strip()
    return "unknown"


def _prune_and_check(store: dict[str, deque[float]], key: str, limit: int, window_sec: float, record: bool) -> bool:
    now = time.monotonic()
    with _RATE_LOCK:
        q = store.get(key)
        if q is None:
            if not record:
                return False
            q = deque()
            store[key] = q

        while q and (now - q[0]) > window_sec:
            q.popleft()

        exceeded = len(q) >= limit
        if record and not exceeded:
            q.append(now)

        if not q and key in store:
            del store[key]

        return exceeded


def _is_rate_limited(store: dict[str, deque[float]], key: str, limit: int, window_sec: float) -> bool:
    return _prune_and_check(store, key, limit=limit, window_sec=window_sec, record=False)


def _record_rate_hit(store: dict[str, deque[float]], key: str, limit: int, window_sec: float) -> bool:
    return _prune_and_check(store, key, limit=limit, window_sec=window_sec, record=True)


def _signing_key() -> bytes:
    seed = SESSION_SECRET or API_TOKEN or DASHBOARD_PASSWORD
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
    cookie_val = request.cookies.get(COOKIE_NAME)
    if DASHBOARD_PASSWORD and _valid_session_cookie(cookie_val):
        return True

    if API_TOKEN and x_api_key and hmac.compare_digest(x_api_key, API_TOKEN):
        return True

    if API_TOKEN and not DASHBOARD_PASSWORD and _valid_session_cookie(cookie_val):
        return True

    return False


def _enforce_auth(request: Request, x_api_key: str = ""):
    if not _is_authenticated(request, x_api_key=x_api_key):
        raise HTTPException(status_code=401, detail="Niet ingelogd of ongeldige API-sleutel")


def require_token(request: Request, x_api_key: str = Header(default="")):
    ip = _client_ip(request)
    if _is_rate_limited(_MUTATE_ATTEMPTS, ip, limit=45, window_sec=60.0):
        raise HTTPException(status_code=429, detail="Te veel verzoeken; probeer het over een minuut opnieuw")
    _enforce_auth(request, x_api_key=x_api_key)
    _record_rate_hit(_MUTATE_ATTEMPTS, ip, limit=45, window_sec=60.0)


def require_token_reads(request: Request, x_api_key: str = Header(default="")):
    if PROTECT_READS:
        _enforce_auth(request, x_api_key=x_api_key)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.start_scheduler()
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


app = FastAPI(
    title="Bitvavo Trading Engine + F.R.I.D.A.Y.",
    lifespan=lifespan,
    default_response_class=SafeJSONResponse,
    docs_url=None if IS_PROD else "/docs",
    redoc_url=None if IS_PROD else "/redoc",
    openapi_url=None if IS_PROD else "/openapi.json",
)


class LoginPayload(BaseModel):
    password: str = Field("", max_length=256)
    api_key: str = Field("", max_length=256)


class MarketPayload(BaseModel):
    market: str = Field(..., pattern=r"^[A-Z0-9]{1,12}-EUR$")


class DepositPayload(BaseModel):
    amount: float = Field(..., gt=0, le=5000)
    note: str = Field("Handmatige bijstorting via dashboard", min_length=1, max_length=120)


class VersionPayload(BaseModel):
    version: int = Field(..., ge=1, le=100000)


class SwitchStrategyPayload(BaseModel):
    version: int | None = Field(default=None, ge=1, le=100000)
    best_candidate: bool = False
    force: bool = False


class IdeaFactoryPayload(BaseModel):
    iterations: int = Field(120, ge=1, le=5000)
    promote_best: bool = True


class EvolutionPayload(BaseModel):
    population: int | None = Field(default=None, ge=8, le=80)
    generations: int | None = Field(default=None, ge=1, le=30)
    time_budget: float | None = Field(default=None, ge=10, le=900)
    promote: bool = True
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class FridayCommandPayload(BaseModel):
    command: str = Field(..., min_length=1, max_length=500)


class FridayProposalPayload(BaseModel):
    market: str = Field(..., pattern=r"^[A-Z0-9]{1,12}-EUR$")
    side: str = Field("buy", pattern=r"^(buy|sell)$")
    notional_eur: float | None = Field(default=None, gt=0, le=100000)
    regime: str = Field("MANUAL_PROPOSAL", max_length=64)
    rationale: str = Field("", max_length=400)


class FridayDecisionPayload(BaseModel):
    approve: bool


@app.get("/healthz")
def healthz():
    return {"status": "ok", "mode": engine.mode, "desk": "F.R.I.D.A.Y."}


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
def api_login(payload: LoginPayload, request: Request, response: Response):
    ip = _client_ip(request)
    if _is_rate_limited(_LOGIN_FAILURES, ip, limit=10, window_sec=300.0):
        raise HTTPException(status_code=429, detail="Te veel mislukte inlogpogingen; wacht even en probeer opnieuw")

    pwd = (payload.password or "").strip()
    key = (payload.api_key or "").strip()

    pwd_ok = bool(DASHBOARD_PASSWORD and pwd and hmac.compare_digest(pwd, DASHBOARD_PASSWORD))
    key_ok = bool(API_TOKEN and key and hmac.compare_digest(key, API_TOKEN))

    if not pwd_ok and not key_ok:
        _record_rate_hit(_LOGIN_FAILURES, ip, limit=10, window_sec=300.0)
        raise HTTPException(status_code=401, detail="Onjuist wachtwoord of API-sleutel")

    cookie_val = _create_session_cookie_value()
    is_https = IS_PROD or bool(os.getenv("HTTPS_ONLY", ""))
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
    data["friday"] = desk.run_desk_brief(trigger_scan=False, sync_signals=False)
    data["friday_proposals"] = desk.list_proposals("pending")
    if not EXPOSE_NTFY_TOPIC:
        data.pop("ntfy_topic", None)
    return SafeJSONResponse(data)


@app.post("/api/deposit", dependencies=[Depends(require_token)])
def api_deposit(payload: DepositPayload):
    try:
        return SafeJSONResponse(engine.deposit_eur(amount=payload.amount, note=payload.note))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Bijstorten mislukt")


@app.get("/api/improvement-brief", dependencies=[Depends(require_token_reads)])
def api_improvement_brief():
    return SafeJSONResponse(engine.build_improvement_report())


# ---------------- F.R.I.D.A.Y. Multi-Agent Desk Endpoints ----------------
@app.get("/api/friday/brief", dependencies=[Depends(require_token_reads)])
def api_friday_brief(scan: bool = False):
    return SafeJSONResponse(desk.run_desk_brief(trigger_scan=scan, sync_signals=scan))


@app.post("/api/friday/command", dependencies=[Depends(require_token)])
def api_friday_command(payload: FridayCommandPayload):
    try:
        return SafeJSONResponse(desk.handle_command(payload.command))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Commando kon niet worden uitgevoerd")


@app.get("/api/friday/proposals", dependencies=[Depends(require_token_reads)])
def api_friday_proposals(status: str = "pending"):
    st = None if status.lower() == "all" else status
    return SafeJSONResponse({"proposals": desk.list_proposals(st)})


@app.post("/api/friday/proposals", dependencies=[Depends(require_token)])
def api_friday_create_proposal(payload: FridayProposalPayload):
    try:
        return SafeJSONResponse(
            desk.queue_trade_proposal(
                market=payload.market,
                side=payload.side,
                notional_eur=payload.notional_eur,
                regime=payload.regime,
                rationale=payload.rationale,
            )
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Voorstel kon niet worden aangemaakt")


@app.post("/api/friday/proposals/{proposal_id}/decide", dependencies=[Depends(require_token)])
def api_friday_decide_proposal(proposal_id: int, payload: FridayDecisionPayload):
    try:
        return SafeJSONResponse(desk.decide_proposal(proposal_id, approve=payload.approve))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Beslissing kon niet worden verwerkt")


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
    except Exception:
        raise HTTPException(status_code=500, detail="Strategiewissel mislukt")


@app.post("/api/strategy/validate", dependencies=[Depends(require_token)])
def api_strategy_validate(payload: VersionPayload):
    try:
        return engine.validate_version(payload.version)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Validatie mislukt")


@app.post("/api/entries/resume", dependencies=[Depends(require_token)])
def api_entries_resume():
    return engine.resume_entries()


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
    except Exception:
        raise HTTPException(status_code=500, detail="Kooporder mislukt")


@app.post("/api/sell", dependencies=[Depends(require_token)])
def api_sell(payload: MarketPayload):
    try:
        return engine.manual_sell(payload.market)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Verkooporder mislukt")


@app.post("/api/ai/propose", dependencies=[Depends(require_token)])
def api_ai_propose():
    try:
        return engine.propose_ai_improvement()
    except Exception:
        raise HTTPException(status_code=400, detail="AI-voorstel kon niet worden gegenereerd")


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
        engine._say(f"Idea Factory fout opgetreden: {e} | {traceback.format_exc().splitlines()[-3:]}")
        raise HTTPException(status_code=400, detail=f"Idea Factory run mislukt: {e}")


@app.post("/api/evolution/run", dependencies=[Depends(require_token)])
def api_evolution_run(payload: EvolutionPayload):
    """Start het Evolution Lab op de achtergrond (een run duurt enkele minuten)."""
    if getattr(engine, "evolver", None) is None:
        raise HTTPException(status_code=503, detail="Evolution Lab niet beschikbaar (evolution.py ontbreekt)")
    data = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    kwargs = {k: v for k, v in data.items() if v is not None}
    started = engine.start_background_evolution(**kwargs)
    return {"started": started, "is_evolving": engine.is_evolving}


@app.get("/api/evolution/state", dependencies=[Depends(require_token_reads)])
def api_evolution_state():
    return SafeJSONResponse(engine.get_evolution_state())


@app.get("/", response_class=HTMLResponse)
def index():
    if TEMPLATE_PATH.exists():
        return TEMPLATE_PATH.read_text(encoding="utf-8")
    return "<h1>Bitvavo Trading Engine</h1><p>Plaats templates/index.html om het volledige dashboard te laden.</p>"


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
