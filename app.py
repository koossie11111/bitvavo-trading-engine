"""FastAPI dashboard & API with session auth, brute-force protection, CSRF and background bot."""
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from engine import TradingEngine

engine = TradingEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.start_scheduler()
    yield
    engine.stop_scheduler()


app = FastAPI(title="Bitvavo Trading Engine", lifespan=lifespan)

# ---------- security configuration ----------
MAX_FAILED_ATTEMPTS = 5
WINDOW_SECONDS = 900       # 15 minutes
LOCKOUT_SECONDS = 900      # 15 minutes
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


class LoginRequest(BaseModel):
    password: str


class MarketRequest(BaseModel):
    market: str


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


DASHBOARD_HTML = """<!doctype html>
<html lang="nl">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Bitvavo Trading Engine</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    :root {
      --bg: #0d1117; --card: #161b22; --card2: #1c2128; --border: #30363d;
      --text: #e6edf3; --muted: #8b949e; --green: #2ea043; --red: #da3633; --blue: #1f6feb;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; background: var(--bg); color: var(--text);
      font-family: system-ui, -apple-system, sans-serif; padding: 20px;
    }
    .wrap { max-width: 1080px; margin: 0 auto; }
    .topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 16px; }
    .tabs { display: flex; gap: 8px; }
    .tab-btn {
      padding: 8px 14px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--card); color: var(--text); cursor: pointer; font-weight: 600;
    }
    .tab-btn.active { background: var(--blue); border-color: var(--blue); color: #fff; }
    .badge {
      display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem;
      font-weight: 700; background: #21262d; border: 1px solid var(--border); margin-left: 8px;
    }
    .sub { color: var(--muted); font-size: 0.88rem; margin-bottom: 16px; }
    .grid3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 16px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 16px; }
    .label { color: var(--muted); font-size: 0.85rem; margin-bottom: 6px; }
    .big { font-size: 1.65rem; font-weight: 700; }
    .pos { color: #3fb950; }
    .neg { color: #f85149; }
    .btn-primary {
      width: 100%; padding: 12px 16px; border: 0; border-radius: 10px;
      background: var(--blue); color: #fff; font-weight: 700; font-size: 1rem; cursor: pointer;
    }
    .btn-primary:disabled { opacity: 0.65; cursor: not-allowed; }
    .btn-buy {
      padding: 6px 12px; border: 0; border-radius: 7px; background: var(--green);
      color: #fff; font-weight: 600; cursor: pointer;
    }
    .btn-sell {
      padding: 6px 12px; border: 0; border-radius: 7px; background: var(--red);
      color: #fff; font-weight: 600; cursor: pointer;
    }
    .btn-ghost {
      padding: 6px 12px; border: 1px solid var(--border); border-radius: 7px;
      background: var(--card2); color: var(--text); font-weight: 600; cursor: pointer;
    }
    .banner-err {
      background: rgba(218,54,51,0.16); border: 1px solid rgba(248,81,73,0.45);
      color: #ffa198; padding: 10px 14px; border-radius: 10px; margin-bottom: 14px; display: none;
    }
    .search {
      width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--bg); color: var(--text); margin-bottom: 12px;
    }
    .scroll-list { max-height: 360px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; }
    .row-item {
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      background: var(--card2); border: 1px solid rgba(255,255,255,0.04);
      border-radius: 8px; padding: 10px 12px;
    }
    .row-title { font-weight: 700; }
    .row-sub { color: var(--muted); font-size: 0.82rem; margin-top: 2px; }
    .actions { display: flex; align-items: center; gap: 8px; }
    pre.logbox {
      margin: 0; white-space: pre-wrap; word-break: break-word;
      color: var(--muted); font-size: 0.8rem; max-height: 220px; overflow-y: auto;
    }
    .hidden { display: none; }
  </style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="tabs">
      <button class="tab-btn active" id="tabDash" onclick="showTab('dash')">Dashboard</button>
      <button class="tab-btn" id="tabCharts" onclick="showTab('charts')">Grafieken</button>
    </div>
    <button class="btn-ghost" onclick="logout()">Uitloggen</button>
  </div>

  <div id="dashView">
    <div style="display:flex; align-items:center;">
      <h1 style="margin:0; font-size:1.5rem;">Bitvavo Trading Engine</h1>
      <span class="badge" id="modeBadge">LADEN</span>
    </div>
    <div class="sub" id="metaLine">Laatste scan: laden...</div>

    <div class="grid3">
      <div class="card" style="margin:0;">
        <div class="label">Totaal vermogen</div>
        <div class="big" id="equityVal">-</div>
        <div class="row-sub" id="totalPnlSub">-</div>
      </div>
      <div class="card" style="margin:0;">
        <div class="label">Resultaat vandaag</div>
        <div class="big" id="todayPnlVal">-</div>
        <div class="row-sub" id="cashSub">-</div>
      </div>
      <div class="card" style="margin:0;">
        <div class="label">Marktsentiment & Breedte (2-zijdig)</div>
        <div class="big" id="sentimentVal">-</div>
        <div class="row-sub" id="sentimentSub">-</div>
      </div>
    </div>

    <div style="margin: 14px 0;">
      <button class="btn-primary" id="scanBtn" onclick="triggerScan()">Nu scannen</button>
    </div>
    <div class="banner-err" id="errBanner"></div>

    <div class="card">
      <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px;">
        <div class="label" id="marketsTitle" style="margin:0;">MARKTEN</div>
        <button class="btn-ghost" id="filterActiveBtn" onclick="toggleActiveOnly()">Toon alleen kansrijke regimes</button>
      </div>
      <input class="search" id="searchInput" placeholder="Zoek munt (bijv. BTC, ETH, ADA, LINK)..." oninput="renderMarkets()" />
      <div class="scroll-list" id="marketsList"></div>
    </div>

    <div class="card">
      <div class="label">OPEN POSITIES</div>
      <div id="openPositionsList"></div>
    </div>

    <div class="card">
      <div class="label">GESLOTEN TRADES</div>
      <div id="closedTradesList"></div>
    </div>

    <div class="card">
      <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px;">
        <div class="label" style="margin:0;">BOT-TOERNOOI (DAGWINNAAR KRIJGT TAART)</div>
        <button class="btn-ghost" onclick="proposeAi()">AI-voorstel op basis van winnaar</button>
      </div>
      <div class="row-sub" style="margin-bottom:10px;">Profielen draaien mee op dezelfde marktdata als inspiratie voor het lerende deel — nooit automatisch live.</div>
      <div id="tournamentList"></div>
    </div>

    <div class="card">
      <div class="label">AI-ONDERZOEKER</div>
      <div class="row-sub" style="margin-bottom:10px;">Gemini weegt zowel Fear/Greed-sentiment als marktbreedte mee. Voorstellen worden nooit automatisch geactiveerd.</div>
      <button class="btn-ghost" style="width:100%; padding:10px; margin-bottom:12px;" id="aiBtn" onclick="proposeAi()">Nieuwe strategie laten voorstellen</button>
      <div id="strategiesList"></div>
    </div>

    <div class="card">
      <div class="label">LOG</div>
      <pre class="logbox" id="logBox"></pre>
    </div>
  </div>

  <div id="chartsView" class="hidden">
    <div class="card">
      <div style="display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; margin-bottom:12px;">
        <div class="label" style="margin:0;">KOERSGRAFIEK (15M)</div>
        <div style="display:flex; gap:8px;">
          <select class="btn-ghost" id="chartMarket" onchange="loadChart()"></select>
          <button class="btn-ghost" onclick="loadChart()">Vernieuwen</button>
        </div>
      </div>
      <canvas id="priceChart" height="110"></canvas>
    </div>
  </div>
</div>

<script>
let state = null;
let chartInstance = null;
let onlyActiveRegimes = false;

function getCsrf() {
  return (state && state.csrf_token) || sessionStorage.getItem("bte_csrf") || "";
}

async function apiPost(url, bodyObj = null) {
  const opts = {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-CSRF-Token": getCsrf()
    }
  };
  if (bodyObj !== null) opts.body = JSON.stringify(bodyObj);
  const res = await fetch(url, opts);
  if (res.status === 401) {
    window.location.reload();
    throw new Error("Sessie verlopen");
  }
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || "Verzoek mislukt");
  return data;
}

function showError(msg) {
  const el = document.getElementById("errBanner");
  if (!msg) {
    el.style.display = "none";
    el.textContent = "";
    return;
  }
  el.style.display = "block";
  el.textContent = msg;
}

function showTab(tab) {
  const isDash = tab === "dash";
  document.getElementById("dashView").classList.toggle("hidden", !isDash);
  document.getElementById("chartsView").classList.toggle("hidden", isDash);
  document.getElementById("tabDash").classList.toggle("active", isDash);
  document.getElementById("tabCharts").classList.toggle("active", !isDash);
  if (!isDash) {
    populateChartSelect();
    loadChart();
  }
}

function toggleActiveOnly() {
  onlyActiveRegimes = !onlyActiveRegimes;
  document.getElementById("filterActiveBtn").textContent = onlyActiveRegimes
    ? "Toon alle 423 EUR-paren"
    : "Toon alleen kansrijke regimes";
  renderMarkets();
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status?_=" + Date.now());
    if (res.status === 401) {
      window.location.reload();
      return;
    }
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Statusfout");
    state = data;
    if (data.csrf_token) sessionStorage.setItem("bte_csrf", data.csrf_token);
    renderAll();
  } catch (err) {
    showError("Fout bij ophalen status: " + err.message);
  }
}

function fmtEur(v) {
  const n = Number(v || 0);
  return "€" + n.toFixed(2);
}

function renderAll() {
  if (!state) return;
  document.getElementById("modeBadge").textContent = (state.mode || "paper").toUpperCase();
  const scanTxt = state.last_scan ? new Date(state.last_scan).toLocaleTimeString("nl-NL") : "nog niet";
  document.getElementById("metaLine").textContent = `Laatste scan: ${scanTxt} · strategie v${state.active_version || "-"} (${state.engine || "V2"})`;

  const scanBtn = document.getElementById("scanBtn");
  if (state.is_scanning) {
    scanBtn.disabled = true;
    scanBtn.textContent = `Bezig met scannen (${state.scan_progress || "..."})...`;
  } else {
    scanBtn.disabled = false;
    scanBtn.textContent = "Nu scannen";
  }

  document.getElementById("equityVal").textContent = fmtEur(state.equity);
  const totPct = Number(state.pnl_total_pct || 0);
  const totEl = document.getElementById("totalPnlSub");
  totEl.innerHTML = `<span class="${totPct >= 0 ? "pos" : "neg"}">${totPct >= 0 ? "+" : ""}${totPct.toFixed(2)}%</span> sinds start (${fmtEur(state.start_capital)})`;

  const dayPct = Number(state.pnl_today_pct || 0);
  const dayEl = document.getElementById("todayPnlVal");
  dayEl.textContent = `${dayPct >= 0 ? "+" : ""}${dayPct.toFixed(2)}%`;
  dayEl.className = "big " + (dayPct >= 0 ? "pos" : "neg");
  document.getElementById("cashSub").textContent = `Beschikbaar ${fmtEur(state.cash)}`;

  const sent = state.sentiment || {};
  const delta = Number(sent.fng_delta || 0);
  const deltaTxt = delta ? ` (${delta > 0 ? "+" : ""}${delta})` : "";
  document.getElementById("sentimentVal").textContent = `${sent.fng_score ?? "-"}/100 · ${sent.fng_label || "-"}${deltaTxt}`;
  document.getElementById("sentimentSub").textContent = `4H-uptrend breedte: ${sent.breadth_pct ?? 0}% (${sent.trend_count ?? 0} TREND / ${sent.range_count ?? 0} RANGE) · ${sent.stance || ""}`;

  renderMarkets();
  renderOpenPositions();
  renderClosedTrades();
  renderTournament();
  renderStrategies();
  document.getElementById("logBox").textContent = (state.log || []).join("\\n");
}

function marketRank(m, s) {
  if (s.signal === "KOOP") return 0;
  if (s.regime === "TREND" || s.regime === "RANGE") return 1;
  return 2;
}

function renderMarkets() {
  const q = (document.getElementById("searchInput").value || "").trim().toUpperCase();
  const signals = state.signals || {};
  const baseList = (state.markets && state.markets.length) ? state.markets : Object.keys(signals);
  const merged = Array.from(new Set([...baseList, ...Object.keys(signals)]));
  merged.sort((a, b) => {
    const ra = marketRank(a, signals[a] || {});
    const rb = marketRank(b, signals[b] || {});
    return ra !== rb ? ra - rb : a.localeCompare(b);
  });
  const filtered = merged.filter(m => {
    if (q && !m.includes(q)) return false;
    if (onlyActiveRegimes && !q) {
      const s = signals[m] || {};
      return s.signal === "KOOP" || s.regime === "TREND" || s.regime === "RANGE";
    }
    return true;
  });
  document.getElementById("marketsTitle").textContent = `MARKTEN (${filtered.length} / ${merged.length} EUR-PAREN)`;

  const container = document.getElementById("marketsList");
  if (!filtered.length) {
    container.innerHTML = `<div class="row-sub">Geen markten gevonden voor dit filter.</div>`;
    return;
  }
  container.innerHTML = filtered.map(m => {
    const s = signals[m] || {};
    const priceStr = s.price !== undefined ? fmtEur(s.price) : "-";
    const reg = s.regime || "";
    const detail = [
      s.rsi !== undefined ? `RSI ${s.rsi}` : "",
      s.adx !== undefined ? `ADX ${s.adx}` : "",
      s.reason || ""
    ].filter(Boolean).join(" · ");
    return `
      <div class="row-item">
        <div>
          <div class="row-title">${m} ${reg ? `<span class="badge">${reg}</span>` : ""}</div>
          <div class="row-sub">${detail || "Bitvavo EUR-markt"}</div>
        </div>
        <div class="actions">
          <span style="font-weight:600;">${priceStr}</span>
          <button class="btn-buy" onclick="buyMarket('${m}')">Koop</button>
        </div>
      </div>
    `;
  }).join("");
}

function renderOpenPositions() {
  const open = state.open_trades || [];
  const signals = state.signals || {};
  const el = document.getElementById("openPositionsList");
  if (!open.length) {
    el.innerHTML = `<div class="row-sub">Geen open posities</div>`;
    return;
  }
  el.innerHTML = open.map(t => {
    const curPrice = (signals[t.market] && signals[t.market].price) || t.entry_price;
    const pnl = (curPrice - t.entry_price) * t.qty;
    const stop = t.stop_price || t.stop;
    const sentNote = t.fng_score !== null && t.fng_score !== undefined ? ` · F&G ${t.fng_score}` : "";
    return `
      <div class="row-item">
        <div>
          <div class="row-title">${t.market}</div>
          <div class="row-sub">instap ${fmtEur(t.entry_price)} · stop ${fmtEur(stop)}${t.regime ? " · " + t.regime : ""}${sentNote}</div>
        </div>
        <div class="actions">
          <span class="${pnl >= 0 ? "pos" : "neg"}" style="font-weight:700;">${fmtEur(pnl)}</span>
          <button class="btn-sell" onclick="sellMarket('${t.market}')">Verkoop</button>
        </div>
      </div>
    `;
  }).join("");
}

function renderClosedTrades() {
  const closed = state.closed_trades || [];
  const el = document.getElementById("closedTradesList");
  if (!closed.length) {
    el.innerHTML = `<div class="row-sub">Nog geen trades</div>`;
    return;
  }
  el.innerHTML = closed.map(t => {
    const pnl = Number(t.pnl_eur || 0);
    const sentNote = t.fng_score !== null && t.fng_score !== undefined ? ` · F&G ${t.fng_score} (${t.fng_label || ""})` : "";
    return `
      <div class="row-item">
        <div>
          <div class="row-title">${t.market}</div>
          <div class="row-sub">${t.reason || ""}${sentNote}</div>
        </div>
        <span class="${pnl >= 0 ? "pos" : "neg"}" style="font-weight:700;">${fmtEur(pnl)}</span>
      </div>
    `;
  }).join("");
}

function renderTournament() {
  const list = state.tournament || [];
  const el = document.getElementById("tournamentList");
  if (!list.length) {
    el.innerHTML = `<div class="row-sub">Nog geen toernooistanden — start of wacht op een scan.</div>`;
    return;
  }
  el.innerHTML = list.map((b, idx) => {
    const pct = Number(b.day_pnl_pct || 0);
    const cake = b.has_cake ? " 🎂" : "";
    const cakeCount = b.cake_days ? ` · ${b.cake_days}x taart` : "";
    return `
      <div class="row-item">
        <div>
          <div class="row-title">#${idx + 1} ${b.name}${cake}</div>
          <div class="row-sub">Saldo ${fmtEur(b.equity)} · ${b.open_count || 0} open · ${b.closed_trades || 0} gesloten${cakeCount}</div>
        </div>
        <span class="${pct >= 0 ? "pos" : "neg"}" style="font-weight:700;">${pct >= 0 ? "+" : ""}${pct.toFixed(2)}%</span>
      </div>
    `;
  }).join("");
}

function renderStrategies() {
  const strats = state.strategies || [];
  const el = document.getElementById("strategiesList");
  if (!strats.length) {
    el.innerHTML = `<div class="row-sub">Geen strategieën</div>`;
    return;
  }
  el.innerHTML = strats.map(s => {
    const bt = s.backtest || {};
    const cand = bt.candidate || bt;
    const oos = (cand && cand.out_of_sample) || {};
    const ins = (cand && cand.in_sample) || {};
    const canApprove = s.status === "candidate";
    return `
      <div class="row-item" style="align-items:flex-start;">
        <div>
          <div class="row-title">${s.label || ("v" + s.version)} <span class="badge">${s.status}</span></div>
          <div class="row-sub">${s.rationale || ""}</div>
          <div class="row-sub">OOS: ${oos.trades || 0} trades · netto ${fmtEur(oos.net_pnl_eur)} · In-sample: ${ins.trades || 0} trades · netto ${fmtEur(ins.net_pnl_eur)}</div>
        </div>
        ${canApprove ? `<button class="btn-primary" style="width:auto;" onclick="approveStrat(${s.version})">Goedkeuren</button>` : ""}
      </div>
    `;
  }).join("");
}

async function triggerScan() {
  showError("");
  try {
    await apiPost("/api/scan");
    await refreshStatus();
  } catch (err) {
    showError("Scan mislukt: " + err.message);
  }
}

async function buyMarket(market) {
  showError("");
  try {
    await apiPost("/api/buy", { market });
    await refreshStatus();
  } catch (err) {
    showError("Koop mislukt: " + err.message);
  }
}

async function sellMarket(market) {
  showError("");
  try {
    await apiPost("/api/sell", { market });
    await refreshStatus();
  } catch (err) {
    showError("Verkoop mislukt: " + err.message);
  }
}

async function proposeAi() {
  const btn = document.getElementById("aiBtn");
  btn.disabled = true;
  btn.textContent = "Analyseren...";
  showError("");
  try {
    await apiPost("/api/ai/propose");
    await refreshStatus();
  } catch (err) {
    showError("AI-voorstel mislukt: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Nieuwe strategie laten voorstellen";
  }
}

async function approveStrat(version) {
  showError("");
  try {
    await apiPost(`/api/strategies/${version}/approve`);
    await refreshStatus();
  } catch (err) {
    showError("Goedkeuren mislukt: " + err.message);
  }
}

async function logout() {
  try {
    await apiPost("/api/auth/logout");
  } finally {
    sessionStorage.removeItem("bte_csrf");
    window.location.reload();
  }
}

function populateChartSelect() {
  const sel = document.getElementById("chartMarket");
  const list = (state && state.markets && state.markets.length) ? state.markets : ["BTC-EUR", "ETH-EUR", "SOL-EUR"];
  const cur = sel.value || "BTC-EUR";
  sel.innerHTML = list.map(m => `<option value="${m}" ${m === cur ? "selected" : ""}>${m}</option>`).join("");
}

async function loadChart() {
  const market = document.getElementById("chartMarket").value || "BTC-EUR";
  const res = await fetch(`/api/candles?market=${encodeURIComponent(market)}&limit=80`);
  if (!res.ok) return;
  const rows = await res.json();
  const labels = rows.map(r => new Date(r.ts).toLocaleTimeString("nl-NL", { hour: "2-digit", minute: "2-digit" }));
  const prices = rows.map(r => r.close);
  const ctx = document.getElementById("priceChart").getContext("2d");
  if (chartInstance) chartInstance.destroy();
  chartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [{ label: `${market} (15m close)`, data: prices, borderColor: "#58a6ff", borderWidth: 2, pointRadius: 0 }]
    },
    options: { responsive: true, plugins: { legend: { labels: { color: "#e6edf3" } } } }
  });
}

refreshStatus();
setInterval(refreshStatus, 5000);
</script>
</body>
</html>
"""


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


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    if not _get_password():
        return HTMLResponse(
            "<h2>DASHBOARD_PASSWORD ontbreekt</h2><p>Stel DASHBOARD_PASSWORD in bij de Railway-variabelen.</p>",
            status_code=503,
        )
    if not _current_session(request):
        return HTMLResponse(LOGIN_HTML, status_code=200)
    return HTMLResponse(DASHBOARD_HTML, status_code=200)


@app.get("/api/status")
def status(request: Request):
    sess = _require_auth(request)
    data = engine.status()
    data["csrf_token"] = sess.get("csrf", "")
    return data


@app.get("/api/candles")
def candles(request: Request, market: str = "BTC-EUR", limit: int = 80):
    _require_auth(request)
    df = engine.candles(market.upper(), min(max(limit, 10), 250), "15m")
    return df[["ts", "open", "high", "low", "close", "volume"]].to_dict(orient="records")


@app.post("/api/scan")
def scan(request: Request):
    sess = _require_auth(request)
    _require_csrf(request, sess)
    started = engine.start_background_scan(source="manual")
    return {"ok": True, "started": started, "is_scanning": engine.is_scanning}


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
