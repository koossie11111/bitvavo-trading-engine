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
    return """
    <!doctype html>
    <html lang="nl">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>Bitvavo Trading Engine</title>
      <style>
        :root {
          --bg: #0b1120;
          --panel: #111827;
          --panel-2: #1e293b;
          --border: #283548;
          --text: #e5e7eb;
          --muted: #94a3b8;
          --accent: #3b82f6;
          --accent-hover: #2563eb;
          --pos: #22c55e;
          --neg: #ef4444;
        }
        * { box-sizing: border-box; }
        body {
          font-family: Inter, system-ui, -apple-system, sans-serif;
          margin: 0;
          padding: 20px 24px 48px;
          background: var(--bg);
          color: var(--text);
        }
        .topbar {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: center;
          gap: 12px;
          margin-bottom: 14px;
        }
        h1 { margin: 0; font-size: 22px; font-weight: 700; }
        .sub-toggle {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          color: var(--muted);
          font-size: 13px;
          margin-top: 4px;
          cursor: pointer;
          user-select: none;
          padding: 3px 8px;
          margin-left: -8px;
          border-radius: 6px;
          transition: background 0.15s ease, color 0.15s ease;
        }
        .sub-toggle:hover {
          background: rgba(30, 41, 59, 0.75);
          color: var(--text);
        }
        .sub-chevron {
          font-size: 11px;
          display: inline-block;
          transition: transform 0.15s ease;
        }
        .sub-chevron.open {
          transform: rotate(90deg);
        }
        .meta-drawer {
          display: none;
          background: var(--panel);
          border: 1px solid var(--border);
          border-radius: 12px;
          padding: 14px 16px;
          margin-bottom: 14px;
        }
        .meta-drawer.open {
          display: block;
        }
        .meta-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
          gap: 14px;
          font-size: 13px;
        }
        .meta-box-title {
          font-size: 11px;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          color: var(--muted);
          font-weight: 700;
          margin-bottom: 6px;
        }
        .meta-kv {
          display: flex;
          justify-content: space-between;
          gap: 10px;
          padding: 4px 0;
          border-bottom: 1px dashed rgba(40, 53, 72, 0.7);
        }
        .meta-kv:last-child { border-bottom: 0; }
        .actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
        .tabs {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
          margin-bottom: 18px;
          border-bottom: 1px solid var(--border);
          padding-bottom: 10px;
        }
        .tab-btn {
          background: var(--panel);
          color: var(--muted);
          border: 1px solid var(--border);
          border-radius: 10px;
          padding: 8px 16px;
          font-size: 13px;
          font-weight: 600;
          cursor: pointer;
        }
        .tab-btn.active {
          background: var(--accent);
          color: #fff;
          border-color: var(--accent);
        }
        .tab-pane { display: none; }
        .tab-pane.active { display: block; }
        button {
          background: var(--accent);
          color: #fff;
          border: 0;
          border-radius: 8px;
          padding: 9px 14px;
          font-size: 13px;
          font-weight: 600;
          cursor: pointer;
        }
        button:hover { background: var(--accent-hover); }
        button.secondary { background: var(--panel-2); border: 1px solid var(--border); }
        button.secondary:hover { background: #273549; }
        button.success { background: #16a34a; }
        button.success:hover { background: #15803d; }
        button.danger { background: #dc2626; padding: 5px 10px; font-size: 12px; }
        button.danger:hover { background: #b91c1c; }
        button.buy-btn { background: #16a34a; padding: 4px 10px; font-size: 11px; border-radius: 999px; }
        button.buy-btn:hover { background: #15803d; }
        .grid-kpi {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
          gap: 12px;
          margin-bottom: 12px;
        }
        .card {
          background: var(--panel);
          border: 1px solid var(--border);
          border-radius: 12px;
          padding: 14px 16px;
        }
        .kpi-card {
          cursor: pointer;
          user-select: none;
          transition: border-color 0.15s ease, background 0.15s ease, transform 0.12s ease;
        }
        .kpi-card:hover {
          border-color: #475569;
          background: #151f32;
        }
        .kpi-card.active {
          border-color: var(--accent);
          background: #162238;
        }
        .kpi-top {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 6px;
        }
        .kpi-hint {
          font-size: 10px;
          color: var(--muted);
          opacity: 0.85;
        }
        .kpi-drawer {
          display: none;
          background: var(--panel);
          border: 1px solid var(--border);
          border-radius: 12px;
          padding: 14px 16px;
          margin-bottom: 18px;
        }
        .kpi-drawer.open {
          display: block;
        }
        .kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
        .kpi-val { font-size: 20px; font-weight: 700; margin-top: 5px; }
        .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
        .pos { color: var(--pos); }
        .neg { color: var(--neg); }
        .grid-2 {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
          gap: 16px;
          margin-bottom: 18px;
        }
        .section-title {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: center;
          gap: 8px;
          margin: 0 0 12px;
          font-size: 15px;
          font-weight: 700;
        }
        table { width: 100%; border-collapse: collapse; font-size: 13px; }
        th, td {
          text-align: left;
          padding: 8px 8px;
          border-bottom: 1px solid var(--border);
          vertical-align: middle;
        }
        th { color: var(--muted); font-size: 11px; text-transform: uppercase; font-weight: 600; }
        .badge {
          display: inline-block;
          padding: 2px 8px;
          border-radius: 999px;
          font-size: 11px;
          font-weight: 600;
          background: var(--panel-2);
          color: var(--text);
        }
        .badge-active { background: rgba(34, 197, 94, 0.18); color: #86efac; }
        .badge-cand { background: rgba(245, 158, 11, 0.18); color: #fcd34d; }
        .badge-neg { background: rgba(239, 68, 68, 0.22); color: #fca5a5; }
        .badge-sell-now {
          display: inline-block;
          margin-top: 4px;
          padding: 2px 8px;
          border-radius: 999px;
          font-size: 11px;
          font-weight: 700;
          background: rgba(239, 68, 68, 0.22);
          color: #fca5a5;
          border: 1px solid rgba(239, 68, 68, 0.45);
        }
        .alert-item {
          display: flex;
          justify-content: space-between;
          align-items: flex-start;
          gap: 12px;
          padding: 9px 12px;
          border-radius: 10px;
          background: var(--panel-2);
          border: 1px solid var(--border);
          margin-bottom: 8px;
          font-size: 13px;
        }
        .alert-sell-now {
          border-color: rgba(239, 68, 68, 0.55);
          background: rgba(127, 29, 29, 0.24);
        }
        .alert-buy {
          border-color: rgba(34, 197, 94, 0.45);
          background: rgba(20, 83, 45, 0.22);
        }
        input[type="text"] {
          background: var(--panel-2);
          color: var(--text);
          border: 1px solid var(--border);
          border-radius: 8px;
          padding: 7px 11px;
          font-size: 13px;
        }
        .table-wrap { max-height: 360px; overflow: auto; }
        pre {
          margin: 0;
          background: #060a14;
          border: 1px solid var(--border);
          border-radius: 10px;
          padding: 12px;
          font-size: 12px;
          line-height: 1.45;
          max-height: 290px;
          overflow: auto;
          white-space: pre-wrap;
          word-break: break-word;
        }
        .muted { color: var(--muted); font-size: 13px; }
        .coin-list { font-size: 11px; color: var(--muted); margin-top: 2px; }
        a.news-link { color: #93c5fd; text-decoration: none; }
        a.news-link:hover { text-decoration: underline; }
        #toast { font-size: 13px; color: #93c5fd; }
      </style>
    </head>
    <body>
      <div class="topbar">
        <div>
          <h1>Bitvavo Trading Engine</h1>
          <div id="metaToggle" class="sub-toggle" onclick="toggleMetaDrawer()" title="Klik om details in/uit te klappen">
            <span id="metaChevron" class="sub-chevron">▶</span>
            <span id="metaSub">Laden...</span>
          </div>
        </div>
        <div class="actions">
          <span id="toast"></span>
          <button onclick="runScan()">Nu scannen</button>
          <button class="secondary" onclick="refreshNews()">Nieuws verversen</button>
          <button class="secondary" onclick="proposeAi()">AI-voorstel</button>
          <button class="secondary" onclick="refreshStatus()">Ververs</button>
        </div>
      </div>

      <div id="metaDrawer" class="meta-drawer">
        <div id="metaDrawerContent" class="meta-grid">Laden...</div>
      </div>

      <div class="tabs">
        <button id="tabBtnCockpit" class="tab-btn active" onclick="switchTab('cockpit')">1. Trading Cockpit</button>
        <button id="tabBtnLab" class="tab-btn" onclick="switchTab('lab')">2. Nieuws &amp; Lab (5 Bots)</button>
        <button id="tabBtnFactory" class="tab-btn" onclick="switchTab('factory')">3. Idea Factory &amp; Verbeter-log</button>
      </div>

      <div id="kpis" class="grid-kpi"></div>
      <div id="kpiDrawer" class="kpi-drawer"></div>

      <!-- TAB 1: TRADING COCKPIT -->
      <div id="paneCockpit" class="tab-pane active">
        <div class="card" style="margin-bottom: 18px;">
          <div class="section-title">
            <span>Actuele Meldingen (App &amp; Telefoon)</span>
            <span id="pushStatusBadge" class="badge">App-meldingen actief</span>
          </div>
          <div id="alertsBox">Laden...</div>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="section-title"><span>Open Posities</span><span id="openCount" class="badge">0</span></div>
            <div id="openTradesBox" class="table-wrap">Laden...</div>
          </div>

          <div class="card">
            <div class="section-title"><span>Laatste Gesloten Trades</span><span id="closedPnlBadge" class="badge">€0.00</span></div>
            <div id="closedTradesBox" class="table-wrap">Laden...</div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="section-title">
              <span>Strategieën &amp; Kandidaten</span>
              <span id="activeVerBadge" class="badge badge-active">-</span>
            </div>
            <div id="strategiesBox" class="table-wrap">Laden...</div>
          </div>

          <div class="card">
            <div class="section-title">
              <span>Marktsignalen &amp; Filter-uitleg</span>
              <input id="marketFilter" type="text" placeholder="Filter munt (bijv. BTC, SOL, KOOP)..." oninput="renderSignals()" />
            </div>
            <div id="signalsBox" class="table-wrap">Laden...</div>
          </div>
        </div>
      </div>

      <!-- TAB 2: NIEUWS & LAB -->
      <div id="paneLab" class="tab-pane">
        <div class="grid-2">
          <div class="card">
            <div class="section-title">
              <span>Toernooi (3 Tech-bots + 2 Nieuws-bots)</span>
              <span class="muted">Dagkoploper krijgt 🎂</span>
            </div>
            <div id="tournamentBox">Laden...</div>
          </div>

          <div class="card">
            <div class="section-title">
              <span>Invloedssferen — Risico &amp; Baten (14d meting)</span>
              <span id="sentBadge" class="badge">-</span>
            </div>
            <div id="spheresBox">Laden...</div>
            <div id="sentimentBox" style="margin-top: 12px;"></div>
          </div>
        </div>

        <div class="card" style="margin-bottom: 18px;">
          <div class="section-title">
            <span>Live Nieuwsradar (CoinDesk, Cointelegraph, Decrypt, CryptoSlate)</span>
            <span id="newsRiskBadge" class="badge">Laden...</span>
          </div>
          <div id="newsFeedBox" class="table-wrap">Laden...</div>
        </div>

        <div class="card">
          <div class="section-title">
            <span>Engine &amp; Bot Logs</span>
            <span id="lastScanLabel" class="muted"></span>
          </div>
          <pre id="logsBox">Laden...</pre>
        </div>
      </div>

      <!-- TAB 3: IDEA FACTORY & VERBETER-LOG -->
      <div id="paneFactory" class="tab-pane">
        <div class="grid-2">
          <div class="card">
            <div class="section-title">
              <span>Idea Factory (Combinaties &amp; Out-of-Sample Test)</span>
              <div style="display:flex;gap:8px;">
                <button class="success" onclick="runIdeaFactory(120)">Test 120 combinaties</button>
                <button class="secondary" onclick="runIdeaFactory(250)">250 test</button>
              </div>
            </div>
            <div id="factorySummaryBox" style="margin-bottom:10px;">Laden...</div>
            <div id="factoryTopBox" class="table-wrap">Laden...</div>
          </div>

          <div class="card">
            <div class="section-title">
              <span>Verbeter-log voor Bottie &amp; Zelfdiagnose</span>
              <button class="secondary" onclick="copyImprovementReport()">Kopieer Verbeter-log</button>
            </div>
            <div id="improvementInsightsBox" style="margin-bottom:10px;">Laden...</div>
            <pre id="improvementReportBox">Laden...</pre>
          </div>
        </div>
      </div>

      <script>
        let latestData = null;
        let seenAlertKeys = new Set();
        let activeKpiKey = null;

        function toggleMetaDrawer() {
          const drawer = document.getElementById('metaDrawer');
          const chev = document.getElementById('metaChevron');
          const isOpen = drawer.classList.toggle('open');
          chev.classList.toggle('open', isOpen);
          localStorage.setItem('metaDrawerOpen', isOpen ? '1' : '0');
        }

        function toggleKpiDetail(key) {
          activeKpiKey = (activeKpiKey === key) ? null : key;
          if (latestData) renderKpiSection(latestData);
        }

        function switchTab(name) {
          document.getElementById('tabBtnCockpit').classList.toggle('active', name === 'cockpit');
          document.getElementById('tabBtnLab').classList.toggle('active', name === 'lab');
          document.getElementById('tabBtnFactory').classList.toggle('active', name === 'factory');
          document.getElementById('paneCockpit').classList.toggle('active', name === 'cockpit');
          document.getElementById('paneLab').classList.toggle('active', name === 'lab');
          document.getElementById('paneFactory').classList.toggle('active', name === 'factory');
          localStorage.setItem('activeTab', name);
        }

        function setToast(msg) {
          document.getElementById('toast').textContent = msg || '';
          if (msg) setTimeout(() => { if (document.getElementById('toast').textContent === msg) document.getElementById('toast').textContent = ''; }, 4000);
        }

        function fmtPct(v) {
          if (v === null || v === undefined) return '<span class="muted">-</span>';
          const n = Number(v || 0);
          const cls = n > 0 ? 'pos' : (n < 0 ? 'neg' : '');
          return `<span class="${cls}">${n >= 0 ? '+' : ''}${n.toFixed(2)}%</span>`;
        }

        function fmtEur(v) {
          const n = Number(v || 0);
          const cls = n > 0 ? 'pos' : (n < 0 ? 'neg' : '');
          return `<span class="${cls}">${n >= 0 ? '+' : ''}€${n.toFixed(2)}</span>`;
        }

        function triggerBrowserNotify(title, body) {
          if (!('Notification' in window)) return;
          if (Notification.permission === 'granted') {
            new Notification(title, { body });
          } else if (Notification.permission === 'default') {
            Notification.requestPermission().then(perm => {
              if (perm === 'granted') new Notification(title, { body });
            }).catch(() => {});
          }
        }

        async function refreshStatus() {
          const r = await fetch('/api/status?_=' + Date.now());
          const d = await r.json();
          latestData = d;
          const openMarkets = new Set((d.open_trades || []).map(t => t.market));
          const alerts = (d.alerts || []).filter(a => !(a.kind === 'sell_now' && a.market && !openMarkets.has(a.market)));
          alerts.slice(0, 3).forEach(a => {
            const k = `${a.ts}\vert{}${a.title}`;
            if (!seenAlertKeys.has(k)) {
              seenAlertKeys.add(k);
              if (seenAlertKeys.size > 1 && (a.kind === 'sell_now' || a.kind === 'buy' || a.kind === 'news_risk')) {
                triggerBrowserNotify(a.title, a.message);
              }
            }
          });
          renderAll({ ...d, alerts });
        }

        function renderMetaDrawer(d) {
          const p = d.active_params || {};
          const paramRows = Object.entries(p)
            .filter(([k]) => k !== 'engine')
            .map(([k, v]) => `<div class="meta-kv"><span class="muted">${k}</span><strong>${v}</strong></div>`)
            .join('');
          const excludedText = (d.excluded && d.excluded.length) ? d.excluded.join(', ') : 'geen';

          document.getElementById('metaDrawerContent').innerHTML = `
            <div>
              <div class="meta-box-title">Actieve Strategie (v${d.active_version} · ${d.engine})</div>${paramRows || '<div class="muted">Geen parameters</div>'}
            </div>
            <div>
              <div class="meta-box-title">Risico &amp; Limieten</div>
              <div class="meta-kv"><span class="muted">Handelsmodus</span><strong>${d.mode || '-'}</strong></div>
              <div class="meta-kv"><span class="muted">Startkapitaal</span><strong>€${Number(d.start_capital || 0).toFixed(2)}</strong></div>
              <div class="meta-kv"><span class="muted">Max dagverlies</span><strong>${Number(d.max_daily_loss_pct || 0).toFixed(1)}%</strong></div>
              <div class="meta-kv"><span class="muted">Daglimiet geraakt</span><strong>${d.halted ? 'Ja (gepauzeerd)' : 'Nee'}</strong></div>
              <div class="meta-kv"><span class="muted">Uitgesloten markten</span><strong>${excludedText}</strong></div>
            </div>
            <div>
              <div class="meta-box-title">Koppelingen &amp; Scanner</div>
              <div class="meta-kv"><span class="muted">Markten in scan</span><strong>${(d.markets || []).length} EUR-markten</strong></div>
              <div class="meta-kv"><span class="muted">Gemini AI</span><strong>${d.gemini_configured ? 'Actief' : 'Niet ingesteld'}</strong></div>
              <div class="meta-kv"><span class="muted">Telefoonpush (ntfy)</span><strong>${d.push_enabled ? (d.ntfy_topic || 'Actief') : 'Uit'}</strong></div>
              <div class="meta-kv"><span class="muted">Laatste scan</span><strong>${d.last_scan || 'Nog niet gescand'}</strong></div>
            </div>
          `;
        }

        function renderKpiSection(d) {
          const sent = d.sentiment || {};
          const news = d.news || {};
          const eq = Number(d.equity || 0);
          const cash = Number(d.cash || 0);
          const startCap = Number(d.start_capital || 0);
          const posVal = Math.max(0, eq - cash);
          const totalEur = eq - startCap;

          const cards = [
            {
              key: 'equity',
              label: 'EQUITY / CASH',
              val: `€${eq.toFixed(2)}`,
              sub: `Cash: €${cash.toFixed(2)} (start €${startCap.toFixed(0)})`,
            },
            {
              key: 'today',
              label: 'VANDAAG',
              val: fmtPct(d.pnl_today_pct),
              sub: `Totaal: ${fmtPct(d.pnl_total_pct)}`, }, { key: 'fng', label: 'FEAR & GREED', val: `${sent.fng_score ?? '-'} <span class="muted">(${sent.fng_label ?? '-'})</span>`,
              sub: `24u delta: ${Number(sent.fng_delta || 0) >= 0 ? '+' : ''}${sent.fng_delta ?? 0}`, }, { key: 'breadth', label: 'MARKTBREEDTE (4H)', val: `${Number(sent.breadth_pct || 0).toFixed(1)}%`,
              sub: `${sent.uptrend_count ?? 0}/${sent.scanned_count ?? 0} markten in uptrend`,
            },
            {
              key: 'news',
              label: 'NIEUWS & SCANNER',
              val: `${(news.items || []).length} berichten`,
              sub: d.is_scanning ? ('Scan bezig ' + (d.scan_progress || '')) : ((d.markets || []).length + ' EUR-markten'),
            },
          ];

          document.getElementById('kpis').innerHTML = cards.map(c => {
            const isSel = activeKpiKey === c.key;
            return `
              <div class="card kpi-card ${isSel ? 'active' : ''}" onclick="toggleKpiDetail('${c.key}')" title="Klik voor details">
                <div class="kpi-top">
                  <div class="kpi-label">${c.label}</div>
                  <div class="kpi-hint">${isSel ? '▼ sluit' : '▶ details'}</div>
                </div>
                <div class="kpi-val">${c.val}</div>
                <div class="kpi-sub">${c.sub}</div>
              </div>
            `;
          }).join('');

          const drawer = document.getElementById('kpiDrawer');
          if (!activeKpiKey) {
            drawer.classList.remove('open');
            drawer.innerHTML = '';
            return;
          }

          let detailHtml = '';
          if (activeKpiKey === 'equity') {
            detailHtml = `
              <div class="section-title"><span>Details: Equity &amp; Kapitaal</span><button class="secondary" style="padding:4px 10px;font-size:12px;" onclick="toggleKpiDetail('equity')">Sluit</button></div>
              <div class="meta-grid">
                <div>
                  <div class="meta-kv"><span class="muted">Totale Equity</span><strong>€${eq.toFixed(2)}</strong></div>
                  <div class="meta-kv"><span class="muted">Beschikbare Cash</span><strong>€${cash.toFixed(2)}</strong></div>
                  <div class="meta-kv"><span class="muted">Waarde in Open Posities</span><strong>€${posVal.toFixed(2)}</strong></div>
                </div>
                <div>
                  <div class="meta-kv"><span class="muted">Startkapitaal</span><strong>€${startCap.toFixed(2)}</strong></div>
                  <div class="meta-kv"><span class="muted">Netto resultaat (€)</span><strong>${fmtEur(totalEur)}</strong></div>
                  <div class="meta-kv"><span class="muted">Netto resultaat (%)</span><strong>${fmtPct(d.pnl_total_pct)}</strong></div>
                </div>
              </div>
            `;
          } else if (activeKpiKey === 'today') {
            detailHtml = `
              <div class="section-title"><span>Details: Dag- &amp; Totaalprestatie</span><button class="secondary" style="padding:4px 10px;font-size:12px;" onclick="toggleKpiDetail('today')">Sluit</button></div>
              <div class="meta-grid">
                <div>
                  <div class="meta-kv"><span class="muted">Resultaat vandaag</span><strong>${fmtPct(d.pnl_today_pct)}</strong></div>
                  <div class="meta-kv"><span class="muted">Totaalresultaat</span><strong>${fmtPct(d.pnl_total_pct)}</strong></div>
                  <div class="meta-kv"><span class="muted">Gerealiseerd gesloten trades</span><strong>${fmtEur(d.closed_pnl_eur || 0)}</strong></div>
                </div>
                <div>
                  <div class="meta-kv"><span class="muted">Max dagverlieslimiet</span><strong>-${Number(d.max_daily_loss_pct ||
