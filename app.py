from contextlib import asynccontextmanager
import hmac
import math
import os
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from engine import TradingEngine

engine = TradingEngine()
TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "index.html"

# Beveiliging: stel API_TOKEN in (Railway variable). Alle POST-endpoints vereisen dan header X-API-Key.
# Zet PROTECT_READS=true om ook de GET-endpoints (status, brief) af te schermen.
API_TOKEN = os.getenv("API_TOKEN", "").strip()
PROTECT_READS = os.getenv("PROTECT_READS", "false").strip().lower() in ("1", "true", "yes", "on")
EXPOSE_NTFY_TOPIC = os.getenv("EXPOSE_NTFY_TOPIC", "false").strip().lower() in ("1", "true", "yes", "on")


def _check_token(x_api_key: str):
    if not API_TOKEN:
        if engine.mode == "live":
            # Zonder token nooit handelsacties toestaan met echt geld.
            raise HTTPException(status_code=503, detail="Stel API_TOKEN in voordat je live-mode gebruikt")
        return
    if not hmac.compare_digest(x_api_key or "", API_TOKEN):
        raise HTTPException(status_code=401, detail="Niet toegestaan")


def require_token(x_api_key: str = Header(default="")):
    _check_token(x_api_key)


def require_token_reads(x_api_key: str = Header(default="")):
    if PROTECT_READS:
        _check_token(x_api_key)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.start_scheduler()
    try:
        yield
    finally:
        engine.stop_scheduler()


def _json_safe(o):
    """NaN/inf zijn geen geldige JSON (Starlette geeft dan een 500). Zet ze om naar null."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_json_safe(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):  # numpy-scalars
        try:
            return _json_safe(o.item())
        except Exception:
            return str(o)
    return o


class SafeJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return super().render(_json_safe(content))


app = FastAPI(title="Bitvavo Trading Engine", lifespan=lifespan, default_response_class=SafeJSONResponse)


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
