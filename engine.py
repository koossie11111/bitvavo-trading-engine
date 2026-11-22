"""Bitvavo self-improving trading engine (paper by default)."""
import json
import os
import sqlite3
import threading
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def resolve_db_path():
    """DB_PATH env wins; else /data/trading.db (Railway volume); else a local file."""
    if os.getenv("DB_PATH"):
        path = os.environ["DB_PATH"]
    else:
        vol = os.getenv("RAILWAY_VOLUME_MOUNT_PATH", "/data")
        try:
            os.makedirs(vol, exist_ok=True)
            if not os.access(vol, os.W_OK):
                raise OSError("not writable")
            path = os.path.join(vol, "trading.db")
        except OSError:
            path = "trading_memory.db"
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    return path


DB_PATH = resolve_db_path()
API = "https://api.bitvavo.com/v2"

V2_ENGINE = "V2_PRO_REGIME"
V2_LABEL = "V2.0_MULTI_REGIME"
FEE = 0.0025  # Bitvavo taker fee per side
DEFAULT_PARAMS_V2 = {
    "engine": V2_ENGINE,
    "adx_trend": 25.0,
    "adx_range": 20.0,
    "rsi_trend_min": 40.0,
    "rsi_trend_max": 62.0,
    "vol_mult_trend": 1.3,
    "rsi_range_max": 32.0,
    "vol_mult_range": 1.2,
    "atr_stop": 1.8,
    "atr_trail": 1.6,
    "be_trigger_pct": 1.2,
    "be_lock_pct": 0.6,
    "rsi_exit": 75.0,
}
PARAM_BOUNDS_V2 = {
    "adx_trend": (20.0, 40.0, float),
    "adx_range": (10.0, 25.0, float),
    "rsi_trend_min": (30.0, 55.0, float),
    "rsi_trend_max": (55.0, 75.0, float),
    "vol_mult_trend": (0.8, 3.0, float),
    "rsi_range_max": (15.0, 40.0, float),
    "vol_mult_range": (0.8, 3.0, float),
    "atr_stop": (1.0, 4.0, float),
    "atr_trail": (1.0, 4.0, float),
    "be_trigger_pct": (1.0, 3.0, float),
    "be_lock_pct": (0.6, 1.0, float),
    "rsi_exit": (65.0, 90.0, float),
}
DEFAULT_PARAMS = {
    "ema_fast": 12,
    "ema_slow": 26,
    "rsi_period": 14,
    "rsi_min": 45.0,
    "rsi_max": 70.0,
    "atr_period": 14,
    "atr_stop": 2.0,
    "atr_take": 3.0,
}
PARAM_BOUNDS = {
    "ema_fast": (3, 50, int),
    "ema_slow": (10, 200, int),
    "rsi_period": (5, 30, int),
    "rsi_min": (20.0, 60.0, float),
    "rsi_max": (55.0, 90.0, float),
    "atr_period": (5, 30, int),
    "atr_stop": (0.5, 5.0, float),
    "atr_take": (0.5, 10.0, float),
}


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _csv(name, default):
    return [m.strip().upper() for m in os.getenv(name, default).split(",") if m.strip()]


def _bool(name, default):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# ---------- indicators ----------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n):
    pc = df["close"].shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df, p):
    df = df.copy()
    df["ema_f"] = ema(df["close"], p["ema_fast"])
    df["ema_s"] = ema(df["close"], p["ema_slow"])
    df["rsi"] = rsi(df["close"], p["rsi_period"])
    df["atr"] = atr(df, p["atr_period"])
    return df


def sanitize_params(raw):
    if raw.get("engine") == V2_ENGINE:
        out = dict(DEFAULT_PARAMS_V2)
        for k, (lo, hi, typ) in PARAM_BOUNDS_V2.items():
            if k in raw:
                try:
                    out[k] = typ(min(max(float(raw[k]), lo), hi))
                except (TypeError, ValueError):
                    pass
        return out
    out = dict(DEFAULT_PARAMS)
    for k, (lo, hi, typ) in PARAM_BOUNDS.items():
        if k in raw:
            try:
                out[k] = typ(min(max(float(raw[k]), lo), hi))
            except (TypeError, ValueError):
                pass
    if out["ema_fast"] >= out["ema_slow"]:
        out["ema_fast"] = max(3, out["ema_slow"] // 2)
    return out


def is_v2(p):
    return p.get("engine") == V2_ENGINE


def adx(df, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def add_v2_indicators(df):
    df = df.copy()
    df["ema20"] = ema(df["close"], 20)
    df["rsi"] = rsi(df["close"], 14)
    df["atr"] = atr(df, 14)
    df["atr_pct"] = df["atr"] / df["close"] * 100
    df["atr_avg"] = df["atr_pct"].rolling(20).mean()
    df["bbm"] = df["close"].rolling(20).mean()
    sd = df["close"].rolling(20).std(ddof=0)
    df["bbu"], df["bbl"] = df["bbm"] + 2 * sd, df["bbm"] - 2 * sd
    df["vsma"] = df["volume"].rolling(20).mean()
    df["adx"] = adx(df, 14)
    return df


def add_4h_indicators(df):
    df = df.copy()
    df["ema50"] = ema(df["close"], 50)
    df["ema200"] = ema(df["close"], 200)
    return df


def classify(adx_v, uptrend, breaker, close, ema20, rsi_v, vol, vsma, bbl, p):
    """Return (regime, reason, entry_signal). Regime is TREND, RANGE or PAUSE."""
    if breaker:
        return "PAUSE", breaker, False
    if not uptrend:
        return "PAUSE", "4H geen uptrend", False
    if adx_v >= p["adx_trend"]:
        ok = (
            close > ema20
            and p["rsi_trend_min"] <= rsi_v <= p["rsi_trend_max"]
            and vol >= p["vol_mult_trend"] * vsma
        )
        return "TREND", "", bool(ok)
    if adx_v < p["adx_range"]:
        ok = close <= bbl and rsi_v <= p["rsi_range_max"] and vol >= p["vol_mult_range"] * vsma
        return "RANGE", "", bool(ok)
    return "PAUSE", "ADX tussen regimes", False


def metrics(trades, size_pct, capital):
    """trades: list of (exit_ts, net_return_fraction). Fixed position size = size_pct of capital."""
    trades = sorted(trades)
    n = len(trades)
    if not n:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "max_dd_pct": 0.0,
            "profit_factor": None,
            "net_pnl_eur": 0.0,
            "net_pnl_pct": 0.0,
        }
    size = capital * size_pct / 100
    pnl = [r * size for _, r in trades]
    gw, gl = sum(x for x in pnl if x > 0), -sum(x for x in pnl if x < 0)
    eq, peak, mdd = capital, capital, 0.0
    for x in pnl:
        eq += x
        peak = max(peak, eq)
        mdd = min(mdd, (eq - peak) / peak)
    return {
        "trades": n,
        "win_rate": round(sum(1 for x in pnl if x > 0) / n * 100, 1),
        "max_dd_pct": round(mdd * 100, 2),
        "profit_factor": round(gw / gl, 2) if gl else None,
        "net_pnl_eur": round(sum(pnl), 2),
        "net_pnl_pct": round(sum(pnl) / capital * 100, 2),
    }


def simulate_v2(df, p, market):
    """df: 15m bars with indicators plus h4c, h4e50, btc_drop. Returns [(exit_ts, net_ret)]."""
    out, pos, pending = [], None, None
    rows = df.dropna(subset=["adx", "atr_avg", "vsma", "bbl", "h4c", "h4e50", "btc_drop"]).itertuples()
    for r in rows:
        if pending and not pos:
            e = r.open
            pos = {"entry": e, "stop": e - p["atr_stop"] * pending[0], "hi": e, "regime": pending[1]}
        pending = None
        if pos:
            e = pos["entry"]
            if r.low <= pos["stop"]:
                px = min(pos["stop"], r.open)
                out.append((r.ts, px / e - 1 - 2 * FEE))
                pos = None
                continue
            pos["hi"] = max(pos["hi"], r.high)
            if r.high >= e * (1 + p["be_trigger_pct"] / 100):
                pos["stop"] = max(pos["stop"], e * (1 + p["be_lock_pct"] / 100))
            pos["stop"] = max(pos["stop"], pos["hi"] - p["atr_trail"] * r.atr)
            locked = r.close >= e * (1 + p["be_lock_pct"] / 100)
            if r.rsi >= p["rsi_exit"] or (pos["regime"] == "RANGE" and r.close >= r.bbm and locked):
                out.append((r.ts, r.close / e - 1 - 2 * FEE))
                pos = None
            continue
        breaker = "breaker" if (r.atr_pct > 2.5 * r.atr_avg or r.btc_drop < -1.5) else ""
        reg, _, ok = classify(r.adx, r.h4c > r.h4e50, breaker, r.close, r.ema20, r.rsi, r.volume, r.vsma, r.bbl, p)
        if ok:
            pending = (r.atr, reg)
    return out


class TradingEngine:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self.lock = threading.RLock()
        self.mode = os.getenv("TRADING_MODE", "paper").lower()
        self.start_capital = float(os.getenv("START_CAPITAL_EUR", "200.0"))
        self.position_pct = float(os.getenv("POSITION_SIZE_PCT", "5.0"))
        self.min_order = float(os.getenv("MIN_ORDER_EUR", "6.0"))
        self.max_positions = int(os.getenv("MAX_OPEN_POSITIONS", "3"))
        self.max_daily_loss = float(os.getenv("MAX_DAILY_LOSS_PCT", "5.0"))
        self.default_markets = _csv(
            "DEFAULT_MARKETS",
            "BTC-EUR,ETH-EUR,SOL-EUR,XRP-EUR,ADA-EUR,LINK-EUR,AVAX-EUR,DOT-EUR,SUI-EUR",
        )
        self.auto_detect = _bool("AUTO_DETECT_HOLDINGS", "true")
        self.excluded = set(_csv("EXCLUDED_MARKETS", "SHIB-EUR"))
        self.scan_all_eur = _bool("SCAN_ALL_EUR_MARKETS", "true")
        self._eur_markets_cache = (0.0, [])
        self.last_scan = None
        self.last_signals = {}
        self.log = []
        self.scan_log = []
        self._candidate_done = False
        self._init_db()

    # ---------- storage ----------
    def _conn(self):
        c = sqlite3.connect(self.db_path)
        c.row_factory = sqlite3.Row
        return c

    def _init_db(self):
        with self.lock, self._conn() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS trades(
              id INTEGER PRIMARY KEY AUTOINCREMENT, market TEXT, side TEXT, mode TEXT,
              qty REAL, entry_price REAL, stop REAL, take REAL, status TEXT,
              exit_price REAL, pnl_eur REAL, strategy_version INTEGER,
              opened_at TEXT, closed_at TEXT, reason TEXT);
            CREATE TABLE IF NOT EXISTS strategies(
              version INTEGER PRIMARY KEY AUTOINCREMENT, params TEXT, status TEXT,
              source TEXT, score REAL, backtest TEXT, rationale TEXT,
              created_at TEXT, approved_at TEXT);
            CREATE TABLE IF NOT EXISTS logs(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, msg TEXT);
            CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT);
            """)
            for table, col, typ in [
                ("trades", "highest_price", "REAL"),
                ("trades", "stop_price", "REAL"),
                ("trades", "regime", "TEXT"),
                ("strategies", "label", "TEXT"),
            ]:
                if col not in {r[1] for r in c.execute(f"PRAGMA table_info({table})")}:
                    c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
            c.execute("UPDATE trades SET stop_price=stop WHERE stop_price IS NULL")
            c.execute("UPDATE trades SET highest_price=entry_price WHERE highest_price IS NULL")
            if not c.execute("SELECT 1 FROM strategies").fetchone():
                c.execute(
                    "INSERT INTO strategies(params,status,source,created_at,approved_at,rationale)"
                    " VALUES(?,?,?,?,?,?)",
                    (json.dumps(DEFAULT_PARAMS), "active", "default", now_iso(), now_iso(), "Standaardstrategie"),
                )
            if not c.execute("SELECT 1 FROM state WHERE key='cash'").fetchone():
                c.execute("INSERT INTO state VALUES('cash',?)", (str(self.start_capital),))

    def _get(self, key, default=None):
        with self._conn() as c:
            r = c.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def _set(self, key, value):
        with self.lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO state VALUES(?,?)", (key, str(value)))

    def _recent_logs(self, n=15):
        with self._conn() as c:
            rows = c.execute("SELECT ts,msg FROM logs ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [f"{r['ts']} {r['msg']}" for r in reversed(rows)]

    def _say(self, msg):
        line = f"{now_iso()} {msg}"
        self.log.append(line)
        self.log = self.log[-50:]
        try:
            with self.lock, self._conn() as c:
                c.execute("INSERT INTO logs(ts,msg) VALUES(?,?)", (now_iso(), msg))
                c.execute("DELETE FROM logs WHERE id <= (SELECT MAX(id) FROM logs) - 500")
        except sqlite3.Error:
            pass

    def active_strategy(self):
        with self._conn() as c:
            r = c.execute("SELECT * FROM strategies WHERE status='active' ORDER BY version DESC LIMIT 1").fetchone()
        return r["version"], sanitize_params(json.loads(r["params"]))

    # ---------- market data ----------
    @staticmethod
    def _http(url):
        req = urllib.request.Request(url, headers={"User-Agent": "trading-engine/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())

    def candles(self, market, limit=500, interval="15m", end=None):
        url = f"{API}/{market}/candles?interval={interval}&limit={limit}" + (f"&end={end}" if end else "")
        df = pd.DataFrame(self._http(url), columns=["ts", "open", "high", "low", "close", "volume"])
        df = df.astype({"ts": "int64", "open": float, "high": float, "low": float, "close": float, "volume": float})
        return df.sort_values("ts").reset_index(drop=True)

    def history(self, market, interval, total):
        """Page backwards through public candles (max 1000 per request)."""
        frames, end = [], None
        while sum(len(f) for f in frames) < total:
            df = self.candles(market, min(1000, total), interval, end)
            if df.empty:
                break
            frames.append(df)
            end = int(df["ts"].iloc[0]) - 1
            if len(df) < 1000:
                break
        return pd.concat(frames).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)

    def _client(self):
        from python_bitvavo_api.bitvavo import Bitvavo

        return Bitvavo({"APIKEY": os.getenv("BITVAVO_API_KEY", ""), "APISECRET": os.getenv("BITVAVO_API_SECRET", "")})

    def _all_eur_markets(self):
        now = time.time()
        ts, cached = self._eur_markets_cache
        if cached and now - ts < 3600:
            return [m for m in cached if m not in self.excluded and "SHIB" not in m]
        try:
            raw = self._http(f"{API}/markets")
            found = []
            for item in raw:
                m = str(item.get("market", "")).upper()
                status = str(item.get("status", "")).lower()
                if m.endswith("-EUR") and "SHIB" not in m and status in ("trading", ""):
                    found.append(m)
            found = sorted(set(found))
            if found:
                self._eur_markets_cache = (now, found)
                return [m for m in found if m not in self.excluded]
        except Exception as e:
            self._say(f"Kon alle EUR-markten niet ophalen: {e}")
        return [m for m in self.default_markets if m not in self.excluded]

    def scan_markets(self):
        if self.scan_all_eur:
            ms = self._all_eur_markets()
            for t in self.open_trades():
                if t["market"] not in ms and t["market"] not in self.excluded:
                    ms.append(t["market"])
            return ms
        return self.markets()

    def markets(self):
        ms = list(self.default_markets)
        if self.auto_detect and self.mode == "live" and os.getenv("BITVAVO_API_KEY"):
            try:
                for b in self._client().balance({}):
                    m = f"{b['symbol']}-EUR"
                    if b["symbol"] != "EUR" and float(b.get("available", 0)) > 0 and m not in ms:
                        ms.append(m)
            except Exception as e:
                self._say(f"Holdings detectie mislukt: {e}")
        for t in self.open_trades():
            if t["market"] not in ms:
                ms.append(t["market"])
        return [m for m in ms if m not in self.excluded]

    # ---------- accounting ----------
    def open_trades(self):
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM trades WHERE status='open'")]

    def cash(self):
        return float(self._get("cash", self.start_capital))

    def equity(self, prices=None):
        prices = prices or {}
        return self.cash() + sum(t["qty"] * prices.get(t["market"], t["entry_price"]) for t in self.open_trades())

    def _day_start_equity(self, eq):
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._get("day") != today:
            self._set("day", today)
            self._set("day_equity", eq)
            self._set("halted", "0")
        return float(self._get("day_equity", eq))

    # ---------- execution ----------
    def _open(self, market, price, atr_v, version, p, equity, regime=None):
        size = equity * self.position_pct / 100
        size = max(size, self.min_order)
        if size > self.cash() or size < self.min_order:
            return None
        qty = size / price
        if self.mode == "live":
            try:
                res = self._client().placeOrder(market, "buy", "market", {"amountQuote": f"{size:.2f}"})
                if "error" in res:
                    self._say(f"Live order fout {market}: {res['error']}")
                    return None
            except Exception as e:
                self._say(f"Live order fout {market}: {e}")
                return None
        with self.lock, self._conn() as c:
            stop = price - p["atr_stop"] * atr_v
            take = None if is_v2(p) else price + p["atr_take"] * atr_v
            c.execute(
                "INSERT INTO trades(market,side,mode,qty,entry_price,stop,stop_price,highest_price,take,status,"
                "strategy_version,opened_at,regime) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (market, "buy", self.mode, qty, price, stop, stop, price, take, "open", version, now_iso(), regime),
            )
        self._set("cash", self.cash() - size)
        self._say(f"KOOP {market} @ {price:.4f} (€{size:.2f}) {regime or ''}".strip())
        return True

    def _close(self, t, price, reason):
        if t["mode"] == "live":
            try:
                self._client().placeOrder(t["market"], "sell", "market", {"amount": f"{t['qty']:.8f}"})
            except Exception as e:
                self._say(f"Live verkoop fout {t['market']}: {e}")
                return
        pnl = (price - t["entry_price"]) * t["qty"]
        with self.lock, self._conn() as c:
            c.execute(
                "UPDATE trades SET status='closed',exit_price=?,pnl_eur=?,closed_at=?,reason=? WHERE id=?",
                (price, pnl, now_iso(), reason, t["id"]),
            )
        self._set("cash", self.cash() + t["qty"] * price)
        self._say(f"VERKOOP {t['market']} @ {price:.4f} P&L €{pnl:.2f} ({reason})")

    def manual_buy(self, market):
        m = str(market).upper().strip()
        if not m.endswith("-EUR") or m in self.excluded or "SHIB" in m:
            raise ValueError(f"Markt {m} is uitgesloten of ongeldig")
        with self.lock:
            open_m = {t["market"] for t in self.open_trades()}
            if m in open_m:
                raise ValueError(f"Er is al een open positie voor {m}")
            if len(open_m) >= self.max_positions:
                raise ValueError(f"Maximum van {self.max_positions} open posities bereikt")
            if self._get("halted") == "1":
                raise ValueError("Daglimiet bereikt; handel is gepauzeerd")
            version, p = self.active_strategy()
            df = add_v2_indicators(self.candles(m, 250, "15m"))
            last = df.iloc[-1]
            price = float(last.close)
            atr_v = float(last.atr) if pd.notna(last.atr) and float(last.atr) > 0 else price * 0.01
            eq = self.equity({m: price})
            opened = self._open(m, price, atr_v, version, p, eq, regime="MANUAL")
            if not opened:
                raise ValueError("Onvoldoende cash of ordergrootte onder minimum")
            return {"market": m, "price": price}

    def manual_sell(self, market):
        m = str(market).upper().strip()
        with self.lock:
            target = next((t for t in self.open_trades() if t["market"] == m), None)
            if not target:
                raise ValueError(f"Geen open positie gevonden voor {m}")
            sig_price = (self.last_signals.get(m) or {}).get("price")
            if sig_price:
                price = float(sig_price)
            else:
                df = self.candles(m, 5, "15m")
                price = float(df.iloc[-1].close)
            self._close(target, price, "manual_sell")
            return {"market": m, "price": price}

    # ---------- scan ----------
    def _analyze_legacy(self, m, p):
        df = add_indicators(self.candles(m), p)
        last = df.iloc[-1]
        bull = bool(last.ema_f > last.ema_s and p["rsi_min"] <= last.rsi <= p["rsi_max"])
        return {
            "price": float(last.close),
            "rsi": round(float(last.rsi), 1),
            "atr": round(float(last.atr), 4),
            "signal": "KOOP" if bull else "WACHT",
            "_atr": float(last.atr),
            "_entry": bull,
            "_bear": bool(last.ema_f < last.ema_s),
        }

    def _btc_breaker(self):
        """True-ish reason string when BTC-EUR fell more than 1.5% over the last 4 closed 15m candles."""
        df = self.candles("BTC-EUR", 30)
        drop = (df["close"].iloc[-2] / df["close"].iloc[-6] - 1) * 100
        return f"BTC {drop:.1f}% in 1 uur" if drop < -1.5 else ""

    def _analyze_v2(self, m, p, btc_breaker):
        d15 = add_v2_indicators(self.candles(m, 250, "15m"))
        d4 = add_4h_indicators(self.candles(m, 100, "4h"))
        c, h4 = d15.iloc[-2], d4.iloc[-2]  # last fully closed candles
        price = float(d15.iloc[-1].close)
        breaker = btc_breaker
        if not breaker and c.atr_pct > 2.5 * c.atr_avg:
            breaker = f"ATR% {c.atr_pct:.2f} > 2.5x gemiddelde"
        up = bool(h4.close > h4.ema50)
        regime, reason, ok = classify(c.adx, up, breaker, c.close, c.ema20, c.rsi, c.volume, c.vsma, c.bbl, p)
        return {
            "price": price,
            "rsi": round(float(c.rsi), 1),
            "adx": round(float(c.adx), 1),
            "atr": round(float(c.atr), 4),
            "atr_pct": round(float(c.atr_pct), 2),
            "vol_ratio": round(float(c.volume / c.vsma), 2) if c.vsma else None,
            "trend_4h": up,
            "ema50_4h": round(float(h4.ema50), 4),
            "ema200_4h": round(float(h4.ema200), 4),
            "regime": regime,
            "reason": reason,
            "signal": "KOOP" if ok else ("PAUSE" if regime == "PAUSE" else "WACHT"),
            "_atr": float(c.atr),
            "_entry": ok,
            "_bbm": float(c.bbm),
        }

    def _manage_v2(self, t, s, p):
        e, price = t["entry_price"], s["price"]
        hi = max(t.get("highest_price") or e, price)
        stop = t.get("stop_price") or t["stop"]
        if price >= e * (1 + p["be_trigger_pct"] / 100):
            stop = max(stop, e * (1 + p["be_lock_pct"] / 100))
        stop = max(stop, hi - p["atr_trail"] * s["atr"])
        with self.lock, self._conn() as c:
            c.execute("UPDATE trades SET highest_price=?, stop_price=? WHERE id=?", (hi, stop, t["id"]))
        if price <= stop:
            self._close(t, price, "trailing_stop" if stop > e else "stop")
        elif s["rsi"] >= p["rsi_exit"]:
            self._close(t, price, "rsi_take_profit")
        elif t.get("regime") == "RANGE" and price >= s["_bbm"] and price >= e * (1 + p["be_lock_pct"] / 100):
            self._close(t, price, "bollinger_middle")

    def scan(self):
        with self.lock:
            self.scan_log = []
            version, p = self.active_strategy()
            v2 = is_v2(p)
            breaker = ""
            if v2:
                try:
                    breaker = self._btc_breaker()
                except Exception as e:
                    self.scan_log.append(f"BTC-check mislukt: {e}")
                if breaker:
                    self.scan_log.append(f"Circuit breaker actief: {breaker}")
            prices, signals = {}, {}
            target_markets = self.scan_markets()
            batch_size = 25
            for idx in range(0, len(target_markets), batch_size):
                batch = target_markets[idx : idx + batch_size]
                for m in batch:
                    try:
                        signals[m] = self._analyze_v2(m, p, breaker) if v2 else self._analyze_legacy(m, p)
                        prices[m] = signals[m]["price"]
                        s = signals[m]
                        self.scan_log.append(
                            f"{m}: {s.get('regime', '')} {s['signal']} {s.get('reason', '')} RSI {s['rsi']}".replace("  ", " ")
                        )
                    except Exception as e:
                        signals[m] = {"error": str(e)}
                        self.scan_log.append(f"{m}: fout {e}")
                if idx + batch_size < len(target_markets):
                    time.sleep(0.25)
            eq = self.equity(prices)
            day_eq = self._day_start_equity(eq)
            dd = (eq - day_eq) / day_eq * 100 if day_eq else 0.0
            if dd <= -self.max_daily_loss and self._get("halted") != "1":
                self._set("halted", "1")
                for t in self.open_trades():
                    if t["market"] in prices:
                        self._close(t, prices[t["market"]], "daily_hard_stop")
                self._say(f"HARD STOP: dagverlies {dd:.2f}%")
                self.scan_log.append(f"HARD STOP: dagverlies {dd:.2f}%")
            halted = self._get("halted") == "1"
            for t in self.open_trades():
                s = signals.get(t["market"], {})
                if "price" not in s:
                    continue
                if v2:
                    self._manage_v2(t, s, p)
                elif s["price"] <= (t.get("stop_price") or t["stop"]):
                    self._close(t, s["price"], "stop")
                elif t["take"] and s["price"] >= t["take"]:
                    self._close(t, s["price"], "take_profit")
                elif s["_bear"]:
                    self._close(t, s["price"], "ema_cross")
            if not halted:
                open_m = {t["market"] for t in self.open_trades()}
                for m, s in signals.items():
                    if len(open_m) >= self.max_positions:
                        break
                    if m in open_m or m in self.excluded or not s.get("_entry"):
                        continue
                    if self._open(m, s["price"], s["_atr"], version, p, eq, s.get("regime")):
                        open_m.add(m)
            self.last_signals = {m: {k: v for k, v in s.items() if not k.startswith("_")} for m, s in signals.items()}
            self.last_scan = now_iso()
            self.scan_log.append(f"Scan klaar: {len(signals)} markten, {len(self.open_trades())} open")
            return self.last_signals

    # ---------- backtesting ----------
    def _backtest_data(self, bars=4000):
        """15m + 4h history per market plus BTC 1h drop series; cached for 30 minutes."""
        cache = getattr(self, "_bt_cache", None)
        if cache and time.time() - cache[0] < 1800:
            return cache[1]
        markets = [m for m in self.default_markets if m not in self.excluded]
        btc = self.history("BTC-EUR", "15m", bars)
        drop = pd.DataFrame({"ts": btc["ts"], "btc_drop": (btc["close"].pct_change(4) * 100)})
        data = {}
        for m in markets:
            d15 = btc if m == "BTC-EUR" else self.history(m, "15m", bars)
            d4 = add_4h
