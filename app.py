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
    html = """<!doctype html>
<html lang="nl">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Bitvavo Trading Engine</title>
  <style>
    :root { --bg:#0b1120; --panel:#111827; --panel2:#1e293b; --border:#283548; --text:#e5e7eb; --muted:#94a3b8; --accent:#3b82f6; --pos:#22c55e; --neg:#ef4444; }
    * { box-sizing:border-box; }
    body { font-family:Inter,system-ui,sans-serif; margin:0; padding:20px 24px 48px; background:var(--bg); color:var(--text); }
    .topbar { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:14px; }
    h1 { margin:0; font-size:22px; }
    .muted { color:var(--muted); font-size:13px; }
    .actions, .tabs { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; }
    button { background:var(--accent); color:#fff; border:0; border-radius:8px; padding:8px 14px; font-size:13px; font-weight:600; cursor:pointer; }
    button.secondary { background:var(--panel2); border:1px solid var(--border); }
    button.success { background:#16a34a; }
    button.danger { background:#dc2626; padding:5px 10px; font-size:12px; }
    .tab-btn.active { background:var(--accent); color:#fff; }
    .tab-pane { display:none; }
    .tab-pane.active { display:block; }
    .grid-kpi { display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin-bottom:16px; }
    .grid-2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(400px,1fr)); gap:16px; margin-bottom:16px; }
    .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }
    .kpi-val { font-size:20px; font-weight:700; margin-top:4px; }
    .pos { color:var(--pos); }
    .neg { color:var(--neg); }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th, td { text-align:left; padding:7px 8px; border-bottom:1px solid var(--border); }
    th { color:var(--muted); font-size:11px; text-transform:uppercase; }
    pre { margin:0; background:#060a14; border:1px solid var(--border); border-radius:10px; padding:12px; font-size:12px; max-height:320px; overflow:auto; white-space:pre-wrap; }
    .table-wrap { max-height:340px; overflow:auto; }
    input { background:var(--panel2); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:7px 10px; }
  </style>
</head>
<body>
  <div class="topbar">
    <div>
      <h1>Bitvavo Trading Engine</h1>
      <div id="metaSub" class="muted">Laden...</div>
    </div>
    <div class="actions">
      <span id="toast" class="muted"></span>
      <button onclick="runScan()">Nu scannen</button>
      <button class="secondary" onclick="refreshNews()">Nieuws verversen</button>
      <button class="secondary" onclick="proposeAi()">AI-voorstel</button>
      <button class="secondary" onclick="refreshStatus()">Ververs</button>
    </div>
  </div>

  <div class="tabs">
    <button id="tabBtnCockpit" class="tab-btn active" onclick="switchTab('cockpit')">1. Trading Cockpit</button>
    <button id="tabBtnLab" class="tab-btn" onclick="switchTab('lab')">2. Nieuws &amp; Lab (5 Bots)</button>
    <button id="tabBtnFactory" class="tab-btn" onclick="switchTab('factory')">3. Idea Factory &amp; Verbeter-log</button>
  </div>

  <div id="kpis" class="grid-kpi"></div>

  <div id="paneCockpit" class="tab-pane active">
    <div class="grid-2">
      <div class="card"><h3>Open Posities</h3><div id="openTradesBox" class="table-wrap">Laden...</div></div>
      <div class="card"><h3>Laatste Gesloten Trades</h3><div id="closedTradesBox" class="table-wrap">Laden...</div></div>
    </div>
    <div class="grid-2">
      <div class="card"><h3>Strategieën &amp; Kandidaten</h3><div id="strategiesBox" class="table-wrap">Laden...</div></div>
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
          <h3 style="margin:0;">Marktsignalen</h3>
          <input id="marketFilter" placeholder="Filter munt..." oninput="renderSignals()" />
        </div>
        <div id="signalsBox" class="table-wrap">Laden...</div>
      </div>
    </div>
  </div>

  <div id="paneLab" class="tab-pane">
    <div class="grid-2">
      <div class="card"><h3>Toernooi (5 Bots)</h3><div id="tournamentBox">Laden...</div></div>
      <div class="card"><h3>Invloedssferen</h3><div id="spheresBox">Laden...</div><div id="sentimentBox" class="muted" style="margin-top:8px;"></div></div>
    </div>
    <div class="card"><h3>Logs</h3><pre id="logsBox">Laden...</pre></div>
  </div>

  <div id="paneFactory" class="tab-pane">
    <div class="grid-2">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
          <h3 style="margin:0;">Idea Factory</h3>
          <div style="display:flex;gap:8px;">
            <button class="success" onclick="runIdeaFactory(120)">Test 120</button>
            <button class="secondary" onclick="runIdeaFactory(250)">250 test</button>
          </div>
        </div>
        <div id="factorySummaryBox" class="muted" style="margin-bottom:8px;">Laden...</div>
        <div id="factoryTopBox" class="table-wrap">Laden...</div>
      </div>
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
          <h3 style="margin:0;">Verbeter-log voor Bottie</h3>
          <button class="secondary" onclick="copyImprovementReport()">Kopieer Verbeter-log</button>
        </div>
        <pre id="improvementReportBox">Laden...</pre>
      </div>
    </div>
  </div>

  <script>
    let latestData = null;
    function setToast(msg) { document.getElementById('toast').textContent = msg || ''; }
    function switchTab(name) {
      for (const k of ['cockpit', 'lab', 'factory']) {
        document.getElementById('tabBtn' + k[0].toUpperCase() + k.slice(1)).classList.toggle('active', k === name);
        document.getElementById('pane' + k[0].toUpperCase() + k.slice(1)).classList.toggle('active', k === name);
      }
    }
    function fmtPct(v) {
      if (v === null || v === undefined) return '-';
      const n = Number(v || 0);
      return `<span class="${n > 0 ? 'pos' : (n < 0 ? 'neg' : '')}">${n >= 0 ? '+' : ''}${n.toFixed(2)}%</span>`;
    }
    function fmtEur(v) {
      const n = Number(v || 0);
      return `<span class="${n > 0 ? 'pos' : (n < 0 ? 'neg' : '')}">${n >= 0 ? '+' : ''}€${n.toFixed(2)}</span>`;
    }
    async function refreshStatus() {
      const r = await fetch('/api/status?_=' + Date.now());
      const d = await r.json();
      latestData = d;
      const sent = d.sentiment || {};
      const news = d.news || {};
      document.getElementById('metaSub').textContent = `Mode: ${d.mode} · Engine: ${d.engine} · Actief: v${d.active_version}`;
      document.getElementById('kpis').innerHTML = `
        <div class="card"><div class="muted">EQUITY / CASH</div><div class="kpi-val">€${Number(d.equity || 0).toFixed(2)}</div><div class="muted">Cash €${Number(d.cash || 0).toFixed(2)}</div></div>
        <div class="card"><div class="muted">VANDAAG / TOTAAL</div><div class="kpi-val">${fmtPct(d.pnl_today_pct)}</div><div class="muted">Totaal ${fmtPct(d.pnl_total_pct)}</div></div>
        <div class="card"><div class="muted">FEAR &amp; GREED</div><div class="kpi-val">${sent.fng_score ?? '-'}</div><div class="muted">${sent.fng_label ?? '-'}</div></div>
        <div class="card"><div class="muted">MARKTBREEDTE 4H</div><div class="kpi-val">${Number(sent.breadth_pct || 0).toFixed(1)}%</div><div class="muted">${sent.uptrend_count ?? 0}/${sent.scanned_count ?? 0} uptrend</div></div>
        <div class="card"><div class="muted">NIEUWS &amp; MARKTEN</div><div class="kpi-val">${(news.items || []).length}</div><div class="muted">${(d.markets || []).length} EUR-markten</div></div>
      `;
      renderOpenTrades(d.open_trades || []);
      renderClosedTrades(d.closed_trades || []);
      renderStrategies(d.strategies || [], d.active_version);
      renderSignals();
      renderTournament(d.tournament || []);
      renderSpheres(news);
      document.getElementById('sentimentBox').textContent = sent.stance || '';
      document.getElementById('logsBox').textContent = (d.log || []).slice(-35).join('\n') || 'Geen logs';
      renderFactory(d.idea_factory || {});
      document.getElementById('improvementReportBox').textContent = (d.improvement_report && d.improvement_report.text) || '';
    }
    function renderOpenTrades(rows) {
      if (!rows.length) { document.getElementById('openTradesBox').innerHTML = '<div class="muted">Geen open posities.</div>'; return; }
      const sigs = (latestData && latestData.signals) || {};
      document.getElementById('openTradesBox').innerHTML = '<table><thead><tr><th>Markt</th><th>Entry / Nu</th><th>P&amp;L</th><th></th></tr></thead><tbody>' +
        rows.map(t => {
          const cur = (sigs[t.market] && sigs[t.market].price) || t.entry_price;
          return `<tr><td><strong>${t.market}</strong></td><td>€${Number(t.entry_price).toFixed(4)} / €${Number(cur).toFixed(4)}</td><td>${fmtEur((cur - t.entry_price) * t.qty)}</td><td><button class="danger" onclick="manualSell('${t.market}')">Sluit</button></td></tr>`;
        }).join('') + '</tbody></table>';
    }
    function renderClosedTrades(rows) {
      if (!rows.length) { document.getElementById('closedTradesBox').innerHTML = '<div class="muted">Nog geen gesloten trades.</div>'; return; }
      document.getElementById('closedTradesBox').innerHTML = '<table><thead><tr><th>Markt</th><th>P&amp;L</th><th>Reden</th></tr></thead><tbody>' +
        rows.slice(0, 12).map(t => `<tr><td><strong>${t.market}</strong></td><td>${fmtEur(t.pnl_eur)}</td><td>${t.reason || '-'}</td></tr>`).join('') + '</tbody></table>';
    }
    function renderStrategies(rows, activeVer) {
      document.getElementById('strategiesBox').innerHTML = '<table><thead><tr><th>Versie</th><th>Status</th><th>Bron</th><th></th></tr></thead><tbody>' +
        rows.map(s => `<tr><td><strong>v${s.version}</strong> ${s.label || ''}</td><td>${s.status}</td><td>${s.source || '-'}</td><td>${s.version !== activeVer ? `<button class="success" style="padding:4px 9px;font-size:12px;" onclick="approveVer(${s.version})">Activeer</button>` : 'Actief'}</td></tr>`).join('') + '</tbody></table>';
    }
    function renderSignals() {
      const sigs = (latestData && latestData.signals) || {};
      const q = (document.getElementById('marketFilter').value || '').trim().toUpperCase();
      const entries = Object.entries(sigs).filter(([m, s]) => s && 'price' in s && (!q || m.includes(q) || (s.reason || '').toUpperCase().includes(q))).slice(0, 50);
      document.getElementById('signalsBox').innerHTML = '<table><thead><tr><th>Markt</th><th>Prijs</th><th>Regime</th><th>Signaal</th></tr></thead><tbody>' +
        entries.map(([m, s]) => `<tr><td><strong>${m}</strong><div class="muted">${s.reason || ''}</div></td><td>€${Number(s.price).toFixed(4)}</td><td>${s.regime || '-'}</td><td>${s.signal === 'KOOP' ? `<button class="success" style="padding:4px 9px;font-size:12px;" onclick="manualBuy('${m}')">KOOP</button>` : (s.signal || '-')}</td></tr>`).join('') + '</tbody></table>';
    }
    function renderTournament(rows) {
      document.getElementById('tournamentBox').innerHTML = '<table><thead><tr><th>Bot</th><th>Equity</th><th>Vandaag</th><th>Taarten</th></tr></thead><tbody>' +
        rows.map((b, i) => `<tr><td>#${i + 1} ${b.has_cake ? '🎂' : ''} <strong>${b.name}</strong></td><td>€${Number(b.equity || 0).toFixed(2)}</td><td>${fmtPct(b.day_pnl_pct)}</td><td>${b.cake_days ?? 0}</td></tr>`).join('') + '</tbody></table>';
    }
    function renderSpheres(news) {
      const sp = news.spheres || [];
      document.getElementById('spheresBox').innerHTML = '<table><thead><tr><th>Sfeer</th><th>Sent. 6u</th><th>Hit-rate 1u</th></tr></thead><tbody>' +
        sp.map(x => `<tr><td>${x.sphere}</td><td>${Number(x.sentiment_6h || 0).toFixed(2)}</td><td>${x.hit_rate_1h ?? '-'}%</td></tr>`).join('') + '</tbody></table>';
    }
    function renderFactory(f) {
      const top = f.top_5 || [];
      document.getElementById('factorySummaryBox').textContent = `Getest: ${f.total_tested ?? 0} · Laatste run: ${f.last_run || 'nog niet'}`;
      document.getElementById('factoryTopBox').innerHTML = !top.length ? '<div class="muted">Nog geen resultaten.</div>' :
        '<table><thead><tr><th>Idee</th><th>OOS</th><th>Win / Trades</th><th>Score</th></tr></thead><tbody>' +
        top.map((r, i) => `<tr><td>#${i + 1} ${r.archetype}</td><td>${fmtPct(r.oos_pnl_pct)}</td><td>${r.oos_win_rate}% (${r.oos_trades})</td><td>${r.score}</td></tr>`).join('') + '</tbody></table>';
    }
    async function runScan() { setToast('Scan gestart...'); await fetch('/api/scan', { method: 'POST' }); setTimeout(refreshStatus, 600); }
    async function refreshNews() { setToast('Nieuws verversen...'); await fetch('/api/news/refresh', { method: 'POST' }); refreshStatus(); }
    async function proposeAi() { setToast('AI-voorstel maken...'); const r = await fetch('/api/ai/propose', { method: 'POST' }); const j = await r.json().catch(() => ({})); setToast(r.ok ? `Kandidaat v${j.version}` : (j.detail || 'Fout')); refreshStatus(); }
    async function approveVer(version) { await fetch('/api/strategy/approve', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ version }) }); refreshStatus(); }
    async function manualBuy(market) { await fetch('/api/buy', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ market }) }); refreshStatus(); }
    async function manualSell(market) { await fetch('/api/sell', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ market }) }); refreshStatus(); }
    async function runIdeaFactory(iterations) { setToast(`Test ${iterations}...`); await fetch('/api/factory/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ iterations, promote_best: true }) }); refreshStatus(); }
    async function copyImprovementReport() {
      const txt = (latestData && latestData.improvement_report && latestData.improvement_report.text) || '';
      if (txt && navigator.clipboard) { await navigator.clipboard.writeText(txt); setToast('Verbeter-log gekopieerd'); }
    }
    refreshStatus();
    setInterval(refreshStatus, 8000);
  </script>
</body>
</html>"""
    return html


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
