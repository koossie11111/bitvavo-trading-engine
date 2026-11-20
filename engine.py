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

DB_PATH = os.getenv("DB_PATH", "trading_memory.db")
API = "https://api.bitvavo.com/v2"

DEFAULT_PARAMS = {
    "ema_fast": 12, "ema_slow": 26, "rsi_period": 14, "rsi_min": 45.0,
    "rsi_max": 70.0, "atr_period": 14, "atr_stop": 2.0, "atr_take": 3.0,
}
PARAM_BOUNDS = {
    "ema_fast": (3, 50, int), "ema_slow": (10, 200, int), "rsi_period": (5, 30, int),
    "rsi_min": (20.0, 60.0, float), "rsi_max": (55.0, 90.0, float),
    "atr_period": (5, 30, int), "atr_stop": (0.5, 5.0, float), "atr_take": (0.5, 10.0, float),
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
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df, p):
    df = df.copy()
    df["ema_f"] = ema(df["close"], p["ema_fast"])
    df["ema_s"] = ema(df["close"], p["ema_slow"])
    df["rsi"] = rsi(df["close"], p["rsi_period"])
    df["atr"] = atr(df, p["atr_period"])
    return df


def sanitize_params(raw):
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
        self.default_markets = _csv("DEFAULT_MARKETS", "BTC-EUR,ETH-EUR,SOL-EUR,XRP-EUR")
        self.auto_detect = _bool("AUTO_DETECT_HOLDINGS", "true")
        self.excluded = set(_csv("EXCLUDED_MARKETS", "SHIB-EUR"))
        self.last_scan = None
        self.last_signals = {}
        self.log = []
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
            CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT);
            """)
            if not c.execute("SELECT 1 FROM strategies").fetchone():
                c.execute("INSERT INTO strategies(params,status,source,created_at,approved_at,rationale)"
                          " VALUES(?,?,?,?,?,?)",
                          (json.dumps(DEFAULT_PARAMS), "active", "default", now_iso(), now_iso(), "Standaardstrategie"))
            if not c.execute("SELECT 1 FROM state WHERE key='cash'").fetchone():
                c.execute("INSERT INTO state VALUES('cash',?)", (str(self.start_capital),))

    def _get(self, key, default=None):
        with self._conn() as c:
            r = c.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def _set(self, key, value):
        with self.lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO state VALUES(?,?)", (key, str(value)))

    def _say(self, msg):
        self.log.append(f"{now_iso()} {msg}")
        self.log = self.log[-50:]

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

    def candles(self, market, limit=500):
        rows = self._http(f"{API}/{market}/candles?interval=15m&limit={limit}")
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        df = df.astype({"ts": "int64", "open": float, "high": float, "low": float, "close": float, "volume": float})
        return df.sort_values("ts").reset_index(drop=True)

    def _client(self):
        from python_bitvavo_api.bitvavo import Bitvavo
        return Bitvavo({"APIKEY": os.getenv("BITVAVO_API_KEY", ""), "APISECRET": os.getenv("BITVAVO_API_SECRET", "")})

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
    def _open(self, market, price, atr_v, version, p, equity):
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
            c.execute("INSERT INTO trades(market,side,mode,qty,entry_price,stop,take,status,strategy_version,opened_at)"
                      " VALUES(?,?,?,?,?,?,?,?,?,?)",
                      (market, "buy", self.mode, qty, price, price - p["atr_stop"] * atr_v,
                       price + p["atr_take"] * atr_v, "open", version, now_iso()))
        self._set("cash", self.cash() - size)
        self._say(f"KOOP {market} @ {price:.4f} (€{size:.2f})")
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
            c.execute("UPDATE trades SET status='closed',exit_price=?,pnl_eur=?,closed_at=?,reason=? WHERE id=?",
                      (price, pnl, now_iso(), reason, t["id"]))
        self._set("cash", self.cash() + t["qty"] * price)
        self._say(f"VERKOOP {t['market']} @ {price:.4f} P&L €{pnl:.2f} ({reason})")

    # ---------- scan ----------
    def scan(self):
        with self.lock:
            version, p = self.active_strategy()
            prices, signals = {}, {}
            for m in self.markets():
                try:
                    df = add_indicators(self.candles(m), p)
                except Exception as e:
                    signals[m] = {"error": str(e)}
                    continue
                last = df.iloc[-1]
                prices[m] = float(last.close)
                bullish = bool(last.ema_f > last.ema_s and p["rsi_min"] <= last.rsi <= p["rsi_max"])
                signals[m] = {"price": float(last.close), "rsi": round(float(last.rsi), 1),
                              "ema_fast": round(float(last.ema_f), 4), "ema_slow": round(float(last.ema_s), 4),
                              "atr": round(float(last.atr), 4), "signal": "KOOP" if bullish else "WACHT",
                              "_atr": float(last.atr), "_bull": bullish, "_bear": bool(last.ema_f < last.ema_s)}
            eq = self.equity(prices)
            day_eq = self._day_start_equity(eq)
            dd = (eq - day_eq) / day_eq * 100 if day_eq else 0.0
            if dd <= -self.max_daily_loss and self._get("halted") != "1":
                self._set("halted", "1")
                for t in self.open_trades():
                    if t["market"] in prices:
                        self._close(t, prices[t["market"]], "daily_hard_stop")
                self._say(f"HARD STOP: dagverlies {dd:.2f}%")
            halted = self._get("halted") == "1"
            for t in self.open_trades():
                s = signals.get(t["market"], {})
                if "price" not in s:
                    continue
                if s["price"] <= t["stop"]:
                    self._close(t, s["price"], "stop")
                elif s["price"] >= t["take"]:
                    self._close(t, s["price"], "take_profit")
                elif s["_bear"]:
                    self._close(t, s["price"], "ema_cross")
            if not halted:
                open_m = {t["market"] for t in self.open_trades()}
                for m, s in signals.items():
                    if len(open_m) >= self.max_positions:
                        break
                    if m in open_m or m in self.excluded or not s.get("_bull"):
                        continue
                    if self._open(m, s["price"], s["_atr"], version, p, eq):
                        open_m.add(m)
            self.last_signals = {m: {k: v for k, v in s.items() if not k.startswith("_")} for m, s in signals.items()}
            self.last_scan = now_iso()
            return self.last_signals

    # ---------- backtesting ----------
    def backtest_params(self, params, df=None, oos_frac=0.3, fee=0.0025):
        """Simulate on the whole series; report in-sample and out-of-sample (last oos_frac) results."""
        p = sanitize_params(params)
        if df is None:
            df = self.candles(self.default_markets[0], 1000)
        df = add_indicators(df, p).dropna().reset_index(drop=True)
        split = int(len(df) * (1 - oos_frac))

        def run(seg):
            cash, qty, entry, stop, take, trades, curve = 1.0, 0.0, 0, 0, 0, [], []
            for r in seg.itertuples():
                if qty:
                    px = None
                    if r.low <= stop: px = stop
                    elif r.high >= take: px = take
                    elif r.ema_f < r.ema_s: px = r.close
                    if px:
                        cash = qty * px * (1 - fee)
                        trades.append(px / entry - 1 - 2 * fee)
                        qty = 0.0
                if not qty and r.ema_f > r.ema_s and p["rsi_min"] <= r.rsi <= p["rsi_max"]:
                    qty = cash * (1 - fee) / r.close
                    entry, stop, take, cash = r.close, r.close - p["atr_stop"] * r.atr, r.close + p["atr_take"] * r.atr, 0.0
                curve.append(cash + qty * r.close)
            ret = (curve[-1] - 1) * 100 if curve else 0.0
            peak, mdd = 1.0, 0.0
            for v in curve:
                peak = max(peak, v)
                mdd = min(mdd, (v - peak) / peak)
            wins = sum(1 for t in trades if t > 0)
            return {"return_pct": round(ret, 2), "trades": len(trades), "max_dd_pct": round(mdd * 100, 2),
                    "win_rate": round(wins / len(trades) * 100, 1) if trades else 0.0}

        ins, oos = run(df.iloc[:split]), run(df.iloc[split:])
        return {"params": p, "in_sample": ins, "out_of_sample": oos, "score": oos["return_pct"] + oos["max_dd_pct"] * 0.5}

    # ---------- AI research ----------
    @staticmethod
    def _is_overloaded(e):
        code = getattr(e, "code", None) or getattr(e, "status_code", None)
        msg = str(e).lower()
        return code in (429, 503) or any(x in msg for x in ("503", "unavailable", "high demand", "overloaded"))

    @staticmethod
    def _fallback_models(client, primary):
        """Other flash/pro text models from the API list, newest-looking first."""
        names = []
        try:
            for m in client.models.list():
                n = (m.name or "").replace("models/", "")
                actions = getattr(m, "supported_actions", None) or []
                if n.startswith("gemini") and n != primary and (not actions or "generateContent" in actions) \
                        and not any(x in n for x in ("embedding", "image", "tts", "live", "audio", "vision", "exp", "thinking")):
                    names.append(n)
        except Exception:
            pass
        names.sort(key=lambda n: ("flash" not in n, "lite" in n, n), reverse=False)
        return names[:2]

    def _generate_with_retry(self, client, model, prompt, attempts=3):
        """Retry on 503/overload with backoff, then try other available models."""
        last = None
        for name in [model, None]:
            candidates = [name] if name else self._fallback_models(client, model)
            for cand in candidates:
                for i in range(attempts):
                    try:
                        return client.models.generate_content(model=cand, contents=prompt), cand
                    except Exception as e:
                        last = e
                        if not self._is_overloaded(e):
                            if name:  # e.g. 404 on the primary: go straight to fallbacks
                                break
                            raise
                        self._say(f"Gemini {cand} overbelast (poging {i + 1}/{attempts})")
                        if i < attempts - 1:
                            time.sleep(2 ** i)
        raise last

    def propose_ai_improvement(self):
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY ontbreekt")
        from google import genai
        _, cur = self.active_strategy()
        with self._conn() as c:
            recent = [dict(r) for r in c.execute(
                "SELECT market,pnl_eur,reason,strategy_version FROM trades WHERE status='closed' ORDER BY id DESC LIMIT 20")]
        prompt = (
            "You are a quantitative research agent for a 15-minute crypto EMA/RSI/ATR strategy. "
            f"Current params: {json.dumps(cur)}. Allowed ranges: "
            f"{json.dumps({k: [v[0], v[1]] for k, v in PARAM_BOUNDS.items()})}. "
            f"Recent closed trades: {json.dumps(recent)}. Propose ONE improved parameter set. "
            'Reply with JSON only: {"params": {...all keys...}, "rationale": "short Dutch explanation"}.')
        client = genai.Client(api_key=key)
        resp, used_model = self._generate_with_retry(client, "gemini-3.8-flash", prompt)
        text = (resp.text or "").strip().strip("`")
        if text.startswith("json"):
            text = text[4:]
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
        bt = self.backtest_params(data.get("params", {}))
        base = self.backtest_params(cur)
        with self.lock, self._conn() as c:
            cur_ = c.execute(
                "INSERT INTO strategies(params,status,source,score,backtest,rationale,created_at) VALUES(?,?,?,?,?,?,?)",
                (json.dumps(bt["params"]), "candidate", used_model, bt["score"],
                 json.dumps({"candidate": bt, "baseline": base}), str(data.get("rationale", ""))[:500], now_iso()))
            version = cur_.lastrowid
        self._say(f"AI kandidaat v{version} (OOS {bt['out_of_sample']['return_pct']}%) wacht op goedkeuring")
        return {"version": version, "status": "candidate", "candidate": bt, "baseline": base}

    def approve(self, version):
        with self.lock, self._conn() as c:
            r = c.execute("SELECT status FROM strategies WHERE version=?", (version,)).fetchone()
            if not r:
                return False
            c.execute("UPDATE strategies SET status='retired' WHERE status='active'")
            c.execute("UPDATE strategies SET status='active',approved_at=? WHERE version=?", (now_iso(), version))
        self._say(f"Strategie v{version} goedgekeurd")
        return True

    # ---------- status ----------
    def status(self):
        prices = {m: s["price"] for m, s in self.last_signals.items() if "price" in s}
        eq = self.equity(prices)
        day_eq = float(self._get("day_equity", eq))
        with self._conn() as c:
            closed = [dict(r) for r in c.execute("SELECT * FROM trades WHERE status='closed' ORDER BY id DESC LIMIT 20")]
            strategies = [dict(r) for r in c.execute("SELECT * FROM strategies ORDER BY version DESC LIMIT 10")]
        total_pnl = sum(t["pnl_eur"] or 0 for t in closed)
        version, params = self.active_strategy()
        for s in strategies:
            s["params"] = json.loads(s["params"])
            s["backtest"] = json.loads(s["backtest"]) if s["backtest"] else None
        return {
            "mode": self.mode, "equity": round(eq, 2), "cash": round(self.cash(), 2),
            "start_capital": self.start_capital, "pnl_total_pct": round((eq / self.start_capital - 1) * 100, 2),
            "pnl_today_pct": round((eq - day_eq) / day_eq * 100, 2) if day_eq else 0.0,
            "halted": self._get("halted") == "1", "max_daily_loss_pct": self.max_daily_loss,
            "open_trades": self.open_trades(), "closed_trades": closed, "closed_pnl_eur": round(total_pnl, 2),
            "signals": self.last_signals, "last_scan": self.last_scan, "active_version": version,
            "active_params": params, "strategies": strategies, "markets": self.markets(),
            "excluded": sorted(self.excluded), "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
            "log": self.log[-15:],
        }
