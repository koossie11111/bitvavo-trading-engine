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


class IdeaFactoryPayload(BaseModel):
    iterations: int = 120
    promote_best: bool = True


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
            const k = `${a.ts}|${a.title}`;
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
              <div class="meta-box-title">Actieve Strategie (v${d.active_version} · ${d.engine})</div>
              ${paramRows || '<div class="muted">Geen parameters</div>'}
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
              sub: `Totaal: ${fmtPct(d.pnl_total_pct)}`,
            },
            {
              key: 'fng',
              label: 'FEAR & GREED',
              val: `${sent.fng_score ?? '-'} <span class="muted">(${sent.fng_label ?? '-'})</span>`,
              sub: `24u delta: ${Number(sent.fng_delta || 0) >= 0 ? '+' : ''}${sent.fng_delta ?? 0}`,
            },
            {
              key: 'breadth',
              label: 'MARKTBREEDTE (4H)',
              val: `${Number(sent.breadth_pct || 0).toFixed(1)}%`,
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
                  <div class="meta-kv"><span class="muted">Max dagverlieslimiet</span><strong>-${Number(d.max_daily_loss_pct || 0).toFixed(1)}%</strong></div>
                  <div class="meta-kv"><span class="muted">Handelsstatus</span><strong>${d.halted ? 'Gepauzeerd (daglimiet)' : 'Actief'}</strong></div>
                  <div class="meta-kv"><span class="muted">Open posities</span><strong>${(d.open_trades || []).length}</strong></div>
                </div>
              </div>
            `;
          } else if (activeKpiKey === 'fng') {
            detailHtml = `
              <div class="section-title"><span>Details: Fear &amp; Greed Index</span><button class="secondary" style="padding:4px 10px;font-size:12px;" onclick="toggleKpiDetail('fng')">Sluit</button></div>
              <div class="meta-grid">
                <div>
                  <div class="meta-kv"><span class="muted">Score &amp; Label</span><strong>${sent.fng_score ?? '-'} (${sent.fng_label ?? '-'})</strong></div>
                  <div class="meta-kv"><span class="muted">24u verandering</span><strong>${Number(sent.fng_delta || 0) >= 0 ? '+' : ''}${sent.fng_delta ?? 0}</strong></div>
                  <div class="meta-kv"><span class="muted">Trailing-stop factor</span><strong>${Number(sent.trail_mult || 1).toFixed(2)}x</strong></div>
                </div>
                <div>
                  <div class="meta-kv"><span class="muted">RSI-exit aanpassing</span><strong>${Number(sent.rsi_exit_shift || 0) >= 0 ? '+' : ''}${Number(sent.rsi_exit_shift || 0).toFixed(1)}</strong></div>
                  <div class="meta-kv"><span class="muted">Actieve houding</span><strong>${sent.stance || '-'}</strong></div>
                </div>
              </div>
            `;
          } else if (activeKpiKey === 'breadth') {
            detailHtml = `
              <div class="section-title"><span>Details: Marktbreedte &amp; Regimes (4H / 15m)</span><button class="secondary" style="padding:4px 10px;font-size:12px;" onclick="toggleKpiDetail('breadth')">Sluit</button></div>
              <div class="meta-grid">
                <div>
                  <div class="meta-kv"><span class="muted">Marktbreedte (4H &gt; EMA50)</span><strong>${Number(sent.breadth_pct || 0).toFixed(1)}%</strong></div>
                  <div class="meta-kv"><span class="muted">Markten in 4H-uptrend</span><strong>${sent.uptrend_count ?? 0} / ${sent.scanned_count ?? 0}</strong></div>
                </div>
                <div>
                  <div class="meta-kv"><span class="muted">TREND-regimes</span><strong>${sent.trend_count ?? 0}</strong></div>
                  <div class="meta-kv"><span class="muted">RANGE-regimes</span><strong>${sent.range_count ?? 0}</strong></div>
                </div>
              </div>
            `;
          } else if (activeKpiKey === 'news') {
            const risks = news.coin_risk || [];
            detailHtml = `
              <div class="section-title"><span>Details: Nieuwsradar &amp; Scanner</span><button class="secondary" style="padding:4px 10px;font-size:12px;" onclick="toggleKpiDetail('news')">Sluit</button></div>
              <div class="meta-grid">
                <div>
                  <div class="meta-kv"><span class="muted">Opgeslagen nieuwsberichten</span><strong>${(news.items || []).length}</strong></div>
                  <div class="meta-kv"><span class="muted">Nieuws-risico munten</span><strong>${risks.length ? risks.join(', ') : 'Geen'}</strong></div>
                  <div class="meta-kv"><span class="muted">Macro risk-off</span><strong>${news.macro_risk_off ? 'Ja' : 'Nee'}</strong></div>
                </div>
                <div>
                  <div class="meta-kv"><span class="muted">Gescande EUR-markten</span><strong>${(d.markets || []).length}</strong></div>
                  <div class="meta-kv"><span class="muted">Scanner status</span><strong>${d.is_scanning ? ('Bezig (' + (d.scan_progress || '') + ')') : 'In rust / gereed'}</strong></div>
                  <div class="meta-kv"><span class="muted">Laatste scan</span><strong>${d.last_scan || 'Nog niet gescand'}</strong></div>
                </div>
              </div>
            `;
          }

          drawer.innerHTML = detailHtml;
          drawer.classList.add('open');
        }

        function renderAll(d) {
          const sent = d.sentiment || {};
          const news = d.news || {};
          document.getElementById('metaSub').textContent =
            `Mode: ${d.mode} · Engine: ${d.engine} · Actieve strategie: v${d.active_version}` +
            (d.halted ? ' · DAGLIMIET ACTIEF (GEPAUZEERD)' : '');
          renderMetaDrawer(d);
          renderKpiSection(d);

          renderAlerts(d.alerts || [], Boolean(d.push_enabled), d.ntfy_topic || '');
          renderTournament(d.tournament || []);
          renderSpheres(news);
          renderSentiment(sent);
          renderNewsFeed(news);
          renderOpenTrades(d.open_trades || []);
          renderClosedTrades(d.closed_trades || [], d.closed_pnl_eur || 0);
          renderStrategies(d.strategies || [], d.active_version);
          renderSignals();
          renderIdeaFactory(d.idea_factory || {});
          renderImprovementReport(d.improvement_report || {});

          document.getElementById('lastScanLabel').textContent = d.last_scan ? ('Laatste scan: ' + d.last_scan) : '';
          document.getElementById('logsBox').textContent = (d.log || []).slice(-35).join('\\n') || 'Geen logs';
        }

        function renderIdeaFactory(f) {
          const top = f.top_5 || [];
          const archs = (f.archetypes || []).join(' · ') || '-';
          document.getElementById('factorySummaryBox').innerHTML = `
            <div class="meta-kv"><span class="muted">Totaal combinaties getest</span><strong>${f.total_tested ?? 0}</strong></div>
            <div class="meta-kv"><span class="muted">Laatste run</span><strong>${f.last_run || 'Nog niet gedraaid'}</strong></div>
            <div class="meta-kv"><span class="muted">Archetypen</span><strong>${archs}</strong></div>
          `;
          if (!top.length) {
            document.getElementById('factoryTopBox').innerHTML = '<div class="muted">Klik op "Test 120 combinaties" om de Idea Factory te starten.</div>';
            return;
          }
          const rows = top.map((r, idx) => `
            <tr>
              <td><strong>#${idx + 1} ${r.archetype}</strong><br><span class="muted">${r.id} · ${r.robust ? 'Robuust OOS' : 'Let op sample/DD'}</span></td>
              <td>${fmtPct(r.oos_pnl_pct)}<br><span class="muted">IS ${Number(r.ins_pnl_pct || 0).toFixed(1)}%</span></td>
              <td>${Number(r.oos_win_rate || 0).toFixed(1)}%<br><span class="muted">${r.oos_trades ?? 0} trades</span></td>
              <td>${fmtPct(r.oos_dd_pct)}</td>
              <td><strong>${Number(r.score || 0).toFixed(2)}</strong></td>
            </tr>
          `).join('');
          document.getElementById('factoryTopBox').innerHTML = `
            <table>
              <thead><tr><th>Idee / Setup</th><th>OOS Rendement</th><th>Win / Trades</th><th>OOS Max DD</th><th>Score</th></tr></thead>
              <tbody>${rows}</tbody>
            </table>
          `;
        }

        function renderImprovementReport(repObj) {
          const rep = repObj.report || {};
          const items = rep.actionable_improvements || [];
          document.getElementById('improvementInsightsBox').innerHTML = items.length
            ? items.map(x => `<div class="alert-item" style="margin-bottom:6px;"><div>${x}</div></div>`).join('')
            : '<div class="muted">Nog geen diagnosepunten.</div>';
          document.getElementById('improvementReportBox').textContent = repObj.text || 'Geen rapport beschikbaar.';
        }

        async function copyImprovementReport() {
          const txt = (latestData && latestData.improvement_report && latestData.improvement_report.text) || '';
          if (!txt) return;
          try {
            await navigator.clipboard.writeText(txt);
            setToast('Verbeter-log gekopieerd naar klembord');
          } catch (_) {
            setToast('Selecteer de tekst hieronder om te kopiëren');
          }
        }

        async function runIdeaFactory(iterations) {
          setToast(`Idea Factory test ${iterations} combinaties...`);
          const r = await fetch('/api/factory/run', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ iterations, promote_best: true }),
          });
          const j = await r.json().catch(() => ({}));
          setToast(r.ok ? `Klaar: ${iterations} combinaties getest` : `Fout: ${j.detail || 'mislukt'}`);
          refreshStatus();
        }

        function renderAlerts(alerts, pushEnabled, topic) {
          const badge = document.getElementById('pushStatusBadge');
          badge.textContent = pushEnabled ? `Telefoonpush actief (${topic})` : 'App-meldingen actief (ntfy optioneel)';
          if (!alerts.length) {
            document.getElementById('alertsBox').innerHTML =
              '<div class="muted">Geen openstaande verkoop- of koopmeldingen op dit moment.</div>';
            return;
          }
          document.getElementById('alertsBox').innerHTML = alerts.slice(0, 6).map(a => {
            const cls = (a.kind === 'sell_now' || a.kind === 'news_risk') ? 'alert-item alert-sell-now' : (a.kind === 'buy' ? 'alert-item alert-buy' : 'alert-item');
            const act = a.kind === 'sell_now' && a.market
              ? `<button class="danger" onclick="manualSell('${a.market}')">Verkoop nu</button>`
              : '';
            return `
              <div class="${cls}">
                <div>
                  <strong>${a.title}</strong> <span class="muted">(${(a.ts || '').replace('T', ' ').slice(11, 19)})</span>
                  <div style="margin-top:2px;">${a.message}</div>
                </div>
                ${act}
              </div>
            `;
          }).join('');
        }

        function renderTournament(rows) {
          if (!rows.length) {
            document.getElementById('tournamentBox').innerHTML = '<div class="muted">Nog geen toernooi-standen beschikbaar.</div>';
            return;
          }
          const body = rows.map((b, i) => {
            let coins = 'geen open munten';
            if (b.open_details && b.open_details.length) {
              coins = b.open_details.map(d => {
                const cls = d.pnl_eur > 0 ? 'pos' : (d.pnl_eur < 0 ? 'neg' : '');
                const sign = d.pnl_eur >= 0 ? '+' : '';
                return `${d.market} (<span class="${cls}">${sign}€${Number(d.pnl_eur).toFixed(2)}</span>)`;
              }).join(' · ');
            } else if (b.open_markets && b.open_markets.length) {
              coins = b.open_markets.join(', ');
            }
            const tag = b.kind === 'news_guard' ? '<span class="badge badge-cand">Nieuws-filter</span>'
                      : (b.kind === 'news_surfer' ? '<span class="badge badge-active">Nieuws-impuls</span>' : '');
            return `
              <tr>
                <td>
                  <strong>#${i + 1} ${b.has_cake ? '🎂' : ''} ${b.name}</strong> ${tag}
                  <div class="coin-list">${coins}</div>
                </td>
                <td>€${Number(b.equity || 0).toFixed(2)}</td>
                <td>${fmtPct(b.day_pnl_pct)}</td>
                <td>${b.open_count ?? 0}</td>
                <td>${b.wins ?? 0}/${b.closed_trades ?? 0}</td>
                <td>${b.cake_days ?? 0} 🎂</td>
              </tr>
            `;
          }).join('');
          document.getElementById('tournamentBox').innerHTML = `
            <table>
              <thead><tr><th>Bot &amp; Munten</th><th>Equity</th><th>Vandaag</th><th>Open</th><th>W/T</th><th>Taarten</th></tr></thead>
              <tbody>${body}</tbody>
            </table>
          `;
        }

        function renderSpheres(news) {
          const spheres = news.spheres || [];
          if (!spheres.length) {
            document.getElementById('spheresBox').innerHTML = '<div class="muted">Nog geen sfeerdata.</div>';
            return;
          }
          const body = spheres.map(s => {
            const sc = Number(s.sentiment_6h || 0);
            const scCls = sc > 0 ? 'pos' : (sc < 0 ? 'neg' : '');
            const hit = s.hit_rate_1h !== null && s.hit_rate_1h !== undefined ? `${s.hit_rate_1h}% (${s.measured_1h})` : 'meten...';
            return `
              <tr>
                <td><strong>${s.sphere}</strong><br><span class="muted">${s.active_count} berichten (6u)</span></td>
                <td><span class="${scCls}">${sc >= 0 ? '+' : ''}${sc.toFixed(2)}</span></td>
                <td>${hit}</td>
                <td>${fmtPct(s.avg_move_1h_pct)}</td>
                <td>${fmtPct(s.worst_move_1h_pct)}</td>
              </tr>
            `;
          }).join('');
          document.getElementById('spheresBox').innerHTML = `
            <table>
              <thead><tr><th>Invloedssfeer</th><th>Sent. 6u</th><th>Hit-rate 1u</th><th>Gem. 1u</th><th>Max Risico 1u</th></tr></thead>
              <tbody>${body}</tbody>
            </table>
          `;
        }

        function renderSentiment(sent) {
          document.getElementById('sentBadge').textContent = `${sent.fng_label || 'Neutral'} (${sent.fng_score ?? '-'})`;
          document.getElementById('sentimentBox').innerHTML = `
            <div style="margin-bottom:6px;"><strong>Houding:</strong> ${sent.stance || '-'}</div>
            <div class="muted">
              Regimes in laatste scan: <strong>${sent.trend_count ?? 0}</strong> TREND ·
              <strong>${sent.range_count ?? 0}</strong> RANGE ·
              Trail-factor: <strong>${Number(sent.trail_mult || 1).toFixed(2)}x</strong> ·
              RSI-exit shift: <strong>${Number(sent.rsi_exit_shift || 0) >= 0 ? '+' : ''}${Number(sent.rsi_exit_shift || 0).toFixed(1)}</strong>
            </div>
          `;
        }

        function renderNewsFeed(news) {
          const items = news.items || [];
          const risks = news.coin_risk || [];
          const badge = document.getElementById('newsRiskBadge');
          badge.textContent = risks.length ? `Risico-alert: ${risks.join(', ')}` : 'Geen actieve nieuws-blokkade';
          badge.className = risks.length ? 'badge badge-neg' : 'badge badge-active';

          if (!items.length) {
            document.getElementById('newsFeedBox').innerHTML = '<div class="muted">Nog geen nieuwsberichten opgehaald. Klik op "Nieuws verversen".</div>';
            return;
          }
          const body = items.slice(0, 20).map(it => {
            const s = Number(it.sentiment || 0);
            const sBadge = s > 0
              ? `<span class="badge badge-active">+${s} Positief</span>`
              : (s < 0 ? `<span class="badge badge-neg">${s} Negatief</span>` : '<span class="badge">0 Neutraal</span>');
            const titleHtml = it.link
              ? `<a class="news-link" href="${it.link}" target="_blank" rel="noopener">${it.title}</a>`
              : it.title;
            return `
              <tr>
                <td><span class="badge">${it.sphere}</span><br><span class="muted">${it.source}</span></td>
                <td>${titleHtml}</td>
                <td><strong>${it.market}</strong></td>
                <td>${sBadge}</td>
                <td>${fmtPct(it.ret_1h)}</td>
              </tr>
            `;
          }).join('');
          document.getElementById('newsFeedBox').innerHTML = `
            <table>
              <thead><tr><th>Sfeer &amp; Bron</th><th>Kop</th><th>Munt</th><th>Score</th><th>Reactie 1u</th></tr></thead>
              <tbody>${body}</tbody>
            </table>
          `;
        }

        function renderOpenTrades(trades) {
          document.getElementById('openCount').textContent = String(trades.length);
          if (!trades.length) {
            document.getElementById('openTradesBox').innerHTML = '<div class="muted">Geen open posities.</div>';
            return;
          }
          const sigs = (latestData && latestData.signals) || {};
          const body = trades.map(t => {
            const cur = (sigs[t.market] && sigs[t.market].price) || t.entry_price;
            const pnl = (cur - t.entry_price) * t.qty;
            const sellBadge = t.sell_now
              ? `<div class="badge-sell-now">VERKOOP NU · ${t.sell_reason || 'signaal'}</div>`
              : '';
            return `
              <tr>
                <td><strong>${t.market}</strong><br><span class="muted">${t.regime || ''}</span>${sellBadge}</td>
                <td>€${Number(t.entry_price).toFixed(4)}<br><span class="muted">nu €${Number(cur).toFixed(4)}</span></td>
                <td>€${Number(t.stop_price || t.stop || 0).toFixed(4)}</td>
                <td>${fmtEur(pnl)}</td>
                <td><button class="danger" onclick="manualSell('${t.market}')">${t.sell_now ? 'Verkoop nu' : 'Sluit'}</button></td>
              </tr>
            `;
          }).join('');
          document.getElementById('openTradesBox').innerHTML = `
            <table>
              <thead><tr><th>Markt</th><th>Entry / Nu</th><th>Stop</th><th>Ongerealiseerd</th><th>Actie</th></tr></thead>
              <tbody>${body}</tbody>
            </table>
          `;
        }

        function renderClosedTrades(trades, totalPnl) {
          document.getElementById('closedPnlBadge').innerHTML = fmtEur(totalPnl);
          if (!trades.length) {
            document.getElementById('closedTradesBox').innerHTML = '<div class="muted">Nog geen gesloten trades.</div>';
            return;
          }
          const body = trades.slice(0, 12).map(t => `
            <tr>
              <td><strong>${t.market}</strong></td>
              <td>${fmtEur(t.pnl_eur)}</td>
              <td><span class="badge">${t.reason || '-'}</span></td>
              <td class="muted">${(t.closed_at || '').replace('T', ' ').slice(0, 16)}</td>
            </tr>
          `).join('');
          document.getElementById('closedTradesBox').innerHTML = `
            <table>
              <thead><tr><th>Markt</th><th>Resultaat</th><th>Reden</th><th>Gesloten</th></tr></thead>
              <tbody>${body}</tbody>
            </table>
          `;
        }

        function renderStrategies(strats, activeVer) {
          document.getElementById('activeVerBadge').textContent = `Actief: v${activeVer}`;
          if (!strats.length) {
            document.getElementById('strategiesBox').innerHTML = '<div class="muted">Geen strategieën.</div>';
            return;
          }
          const body = strats.map(s => {
            const isAct = s.status === 'active';
            const oos = (s.backtest && s.backtest.candidate && s.backtest.candidate.out_of_sample) || null;
            const oosTxt = oos ? `OOS ${oos.net_pnl_pct}% (${oos.trades}t)` : '-';
            const badgeCls = isAct ? 'badge-active' : (s.status === 'candidate' ? 'badge-cand' : '');
            const actBtn = !isAct
              ? `<button class="success" style="padding:5px 10px;font-size:12px;" onclick="approveVer(${s.version})">Activeer</button>`
              : '<span class="muted">Actief</span>';
            return `
              <tr>
                <td><strong>v${s.version}</strong> ${s.label ? ('<span class="muted">(' + s.label + ')</span>') : ''}</td>
                <td><span class="badge ${badgeCls}">${s.status}</span></td>
                <td class="muted">${s.source || '-'}</td>
                <td>${oosTxt}</td>
                <td>${actBtn}</td>
              </tr>
            `;
          }).join('');
          document.getElementById('strategiesBox').innerHTML = `
            <table>
              <thead><tr><th>Versie</th><th>Status</th><th>Bron</th><th>Backtest</th><th>Actie</th></tr></thead>
              <tbody>${body}</tbody>
            </table>
          `;
        }

        function renderSignals() {
          const sigs = (latestData && latestData.signals) || {};
          const q = (document.getElementById('marketFilter').value || '').trim().toUpperCase();
          const entries = Object.entries(sigs)
            .filter(([m, s]) => s && 'price' in s && (!q || m.includes(q) || (s.signal || '').toUpperCase().includes(q) || (s.regime || '').toUpperCase().includes(q) || (s.reason || '').toUpperCase().includes(q)))
            .sort((a, b) => {
              const aBuy = a[1].signal === 'KOOP' ? 0 : 1;
              const bBuy = b[1].signal === 'KOOP' ? 0 : 1;
              return aBuy - bBuy || a[0].localeCompare(b[0]);
            });
          if (!entries.length) {
            document.getElementById('signalsBox').innerHTML = '<div class="muted">Geen signalen gevonden.</div>';
            return;
          }
          const body = entries.slice(0, 60).map(([m, s]) => {
            const sigHtml = s.signal === 'KOOP'
              ? `<button class="buy-btn" onclick="manualBuy('${m}')">KOOP</button>`
              : `<span class="badge">${s.signal || '-'}</span>`;
            const extraInfo = [s.reason, (s.news_flag && s.news_flag !== '-') ? s.news_flag : ''].filter(Boolean).join(' · ');
            return `
              <tr>
                <td><strong>${m}</strong><div class="coin-list">${extraInfo || '-'}</div></td>
                <td>€${Number(s.price).toFixed(4)}</td>
                <td>${s.regime || '-'}</td>
                <td>${s.rsi ?? '-'}</td>
                <td>${s.adx ?? '-'}</td>
                <td>${sigHtml}</td>
              </tr>
            `;
          }).join('');
          document.getElementById('signalsBox').innerHTML = `
            <table>
              <thead><tr><th>Markt &amp; Reden</th><th>Prijs</th><th>Regime</th><th>RSI</th><th>ADX</th><th>Signaal</th></tr></thead>
              <tbody>${body}</tbody>
            </table>
          `;
        }

        async function runScan() {
          setToast('Scan gestart...');
          await fetch('/api/scan', { method: 'POST' });
          setTimeout(refreshStatus, 600);
        }

        async function refreshNews() {
          setToast('Nieuws ophalen...');
          await fetch('/api/news/refresh', { method: 'POST' });
          setToast('Nieuws bijgewerkt');
          refreshStatus();
        }

        async function manualBuy(market) {
          setToast(`${market} kopen...`);
          const r = await fetch('/api/buy', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ market }),
          });
          const j = await r.json().catch(() => ({}));
          setToast(r.ok ? `${market} gekocht @ €${Number(j.price || 0).toFixed(4)}` : `Fout: ${j.detail || 'kopen mislukt'}`);
          refreshStatus();
        }

        async function proposeAi() {
          setToast('AI-voorstel wordt gemaakt...');
          const r = await fetch('/api/ai/propose', { method: 'POST' });
          const j = await r.json();
          setToast(r.ok ? `Kandidaat v${j.version} aangemaakt` : `Fout: ${j.detail || 'onbekend'}`);
          refreshStatus();
        }

        async function approveVer(version) {
          const r = await fetch('/api/strategy/approve', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ version }),
          });
          if (r.ok) {
            setToast(`Strategie v${version} geactiveerd`);
            refreshStatus();
          }
        }

        async function manualSell(market) {
          const r = await fetch('/api/sell', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ market }),
          });
          if (r.ok) {
            setToast(`${market} verkocht`);
            refreshStatus();
          }
        }

        const savedTab = localStorage.getItem('activeTab');
        if (savedTab === 'lab' || savedTab === 'factory') switchTab(savedTab);
        if (localStorage.getItem('metaDrawerOpen') === '1') {
          document.getElementById('metaDrawer').classList.add('open');
          document.getElementById('metaChevron').classList.add('open');
        }
        refreshStatus();
        setInterval(refreshStatus, 8000);
      </script>
    </body>
    </html>
    """


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
