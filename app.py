from contextlib import asynccontextmanager
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from engine import TradingEngine

engine = TradingEngine()
TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.start_scheduler()
    try:
        yield
    finally:
        engine.stop_scheduler()


app = FastAPI(title="Bitvavo Trading Engine", lifespan=lifespan)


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


@app.get("/healthz")
def healthz():
    return {"status": "ok", "mode": engine.mode}


@app.get("/api/status")
def api_status():
    return JSONResponse(engine.status())


@app.get("/api/improvement-brief")
def api_improvement_brief():
    return JSONResponse(engine.build_improvement_report())


@app.post("/api/strategy/switch")
def api_strategy_switch(payload: SwitchStrategyPayload):
    try:
        return engine.switch_strategy(
            version=payload.version,
            use_best_candidate=payload.best_candidate,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/scan")
def api_scan():
    started = engine.start_background_scan(source="manual")
    return {"started": started, "is_scanning": engine.is_scanning}


@app.post("/api/news/refresh")
def api_news_refresh():
    engine.refresh_news(force=True)
    return {"ok": True}


@app.post("/api/buy")
def api_buy(payload: MarketPayload):
    try:
        return engine.manual_buy(payload.market)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/sell")
def api_sell(payload: MarketPayload):
    try:
        return engine.manual_sell(payload.market)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/ai/propose")
def api_ai_propose():
    try:
        return engine.propose_ai_improvement()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/strategy/approve")
def api_strategy_approve(payload: VersionPayload):
    ok = engine.approve(payload.version)
    if not ok:
        raise HTTPException(status_code=404, detail="Strategieversie niet gevonden")
    return {"approved": True, "version": payload.version}


@app.post("/api/factory/run")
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
