from contextlib import asynccontextmanager
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from engine import TradingEngine

engine = TradingEngine()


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


@app.get("/healthz")
def healthz():
    return {"status": "ok", "mode": engine.mode}


@app.get("/api/status")
def api_status():
    return JSONResponse(engine.status())


@app.post("/api/scan")
def api_scan():
    started = engine.start_background_scan(source="manual")
    return {"started": started, "is_scanning": engine.is_scanning}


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


@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <!doctype html>
    <html lang="nl">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>Bitvavo Trading Engine</title>
      <style>
        body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
        .row { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; }
        .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 18px; min-width: 160px; }
        .label { font-size: 12px; color: #94a3b8; text-transform: uppercase; }
        .val { font-size: 20px; font-weight: 700; margin-top: 4px; }
        button { background: #2563eb; color: #fff; border: 0; border-radius: 8px; padding: 10px 14px; cursor: pointer; font-weight: 600; }
        button:hover { background: #1d4ed8; }
        pre { background: #020617; border: 1px solid #1e293b; border-radius: 10px; padding: 14px; overflow: auto; max-height: 360px; }
      </style>
    </head>
    <body>
      <h1>Bitvavo Trading Engine</h1>
      <div class="row">
        <button onclick="runScan()">Nu scannen</button>
        <button onclick="proposeAi()">AI-voorstel genereren</button>
        <button onclick="refreshStatus()">Ververs status</button>
      </div>
      <div id="cards" class="row"></div>
      <h3>Logs</h3>
      <pre id="logs">Laden...</pre>
      <script>
        async function refreshStatus() {
          const r = await fetch('/api/status?_=' + Date.now());
          const d = await r.json();
          const sent = d.sentiment || {};
          document.getElementById('cards').innerHTML = `
            <div class="card"><div class="label">Mode / Engine</div><div class="val">${d.mode} · ${d.engine}</div></div>
            <div class="card"><div class="label">Equity</div><div class="val">€${Number(d.equity || 0).toFixed(2)}</div></div>
            <div class="card"><div class="label">Vandaag</div><div class="val">${Number(d.pnl_today_pct || 0) >= 0 ? '+' : ''}${Number(d.pnl_today_pct || 0).toFixed(2)}%</div></div>
            <div class="card"><div class="label">F&G / Breedte</div><div class="val">${sent.fng_score ?? '-'} · ${sent.breadth_pct ?? 0}%</div></div>
            <div class="card"><div class="label">Scan</div><div class="val">${d.is_scanning ? ('Bezig ' + (d.scan_progress || '')) : 'Klaar'}</div></div>
          `;
          document.getElementById('logs').textContent = (d.log || []).slice(-25).join('\\n');
        }
        async function runScan() {
          await fetch('/api/scan', { method: 'POST' });
          setTimeout(refreshStatus, 600);
        }
        async function proposeAi() {
          const r = await fetch('/api/ai/propose', { method: 'POST' });
          const j = await r.json();
          alert(r.ok ? ('Kandidaat v' + j.version + ' aangemaakt') : ('Fout: ' + (j.detail || 'onbekend')));
          refreshStatus();
        }
        refreshStatus();
        setInterval(refreshStatus, 10000);
      </script>
    </body>
    </html>
    """


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
