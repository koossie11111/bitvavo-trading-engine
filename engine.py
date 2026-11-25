"""Bitvavo trading engine met multi-regime strategie, RSS-invloedssferen, 5-bot toernooi, Idea Factory, AI-voorstellen en 06:00-ochtendrapport."""
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
import numpy as np
import pandas as pd

load_dotenv()


def resolve_db_path():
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
FNG_API = "https://api.alternative.me/fng/?limit=2"

V2_ENGINE = "V2_PRO_REGIME"
V2_LABEL = "V2.0_MULTI_REGIME"
FEE = 0.0025

NEWS_FEEDS = [
    {"source": "CoinDesk", "url": "https://www.coindesk.com/arc/outboundfeeds/rss/", "default_sphere": "Regelgeving & ETF"},
    {"source": "Cointelegraph", "url": "https://cointelegraph.com/rss", "default_sphere": "Adoptie & Sentiment"},
    {"source": "Decrypt", "url": "https://decrypt.co/feed", "default_sphere": "Protocol & Exploits"},
    {"source": "CryptoSlate", "url": "https://cryptoslate.com/feed/", "default_sphere": "Macro & Rente"},
]

SPHERES = [
    "Macro & Rente",
    "Regelgeving & ETF",
    "Protocol & Exploits",
    "Adoptie & Sentiment",
]

SPHERE_KEYWORDS = {
    "Macro & Rente": [
        "fed", "ecb", "interest rate", "inflation", "cpi", "fomc", "powell", "lagarde",
        "recession", "tariff", "treasury", "dollar", "oil", "yield", "macro", "central bank",
    ],
    "Regelgeving & ETF": [
        "sec", "etf", "mica", "regulation", "lawsuit", "court", "approval", "approved",
        "gensler", "blackrock", "fidelity", "institutional", "license", "compliance", "ban",
    ],
    "Protocol & Exploits": [
        "hack", "exploit", "vulnerability", "outage", "halt", "upgrade", "mainnet",
        "fork", "bridge", "drained", "breach", "security", "bug", "validator",
    ],
    "Adoptie & Sentiment": [
        "listing", "listed", "partnership", "adoption", "whale", "surge", "rally",
        "plunge", "crash", "launch", "airdrop", "treasury reserve", "accumulat",
    ],
}

POSITIVE_WORDS = {
    "approve", "approved", "approval", "surge", "rally", "bullish", "inflow", "inflows",
    "adoption", "partnership", "launch", "upgrade", "record", "gain", "soar", "breakout",
    "accumulat", "institutional", "listing", "listed", "greenlight", "boost",
}

NEGATIVE_WORDS = {
    "hack", "hacked", "exploit", "drained", "ban", "banned", "lawsuit", "sue", "sued",
    "crash", "plunge", "bearish", "outflow", "outflows", "halt", "outage", "breach",
    "fraud", "insolvency", "bankrupt", "fine", "crackdown", "tariff", "recession", "liquidation",
}

COIN_ALIASES = {
    "BITCOIN": "BTC",
    "ETHEREUM": "ETH",
    "SOLANA": "SOL",
    "RIPPLE": "XRP",
    "CARDANO": "ADA",
    "CHAINLINK": "LINK",
    "AVALANCHE": "AVAX",
    "POLKADOT": "DOT",
    "DOGECOIN": "DOGE",
    "LITECOIN": "LTC",
    "UNISWAP": "UNI",
    "AAVE": "AAVE",
    "COSMOS": "ATOM",
    "NEAR": "NEAR",
    "APTOS": "APT",
    "ARBITRUM": "ARB",
    "OPTIMISM": "OP",
    "SUI": "SUI",
    "TONCOIN": "TON",
}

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

IDEA_ARCHETYPES = {
    "trend_momentum": {
        "label": "Trend Momentum",
        "overrides": {"adx_trend": 24.0, "rsi_trend_min": 38.0, "rsi_trend_max": 65.0, "vol_mult_trend": 1.25, "atr_trail": 1.75, "be_trigger_pct": 0.85, "rsi_exit": 76.0},
    },
    "dip_mean_reversion": {
        "label": "Dip Mean-Reversion",
        "overrides": {"adx_range": 25.0, "rsi_range_max": 37.0, "vol_mult_range": 1.0, "atr_stop": 1.5, "be_trigger_pct": 0.8, "be_lock_pct": 0.6, "rsi_exit": 72.0},
    },
    "tight_risk_lock": {
        "label": "Strakke Risico-Lock",
        "overrides": {"adx_trend": 28.0, "vol_mult_trend": 1.45, "atr_stop": 1.4, "atr_trail": 1.35, "be_trigger_pct": 0.8, "be_lock_pct": 0.6, "rsi_exit": 71.0},
    },
    "wide_swing_runner": {
        "label": "Ruime Swing-Runner",
        "overrides": {"adx_trend": 25.0, "rsi_trend_min": 37.0, "rsi_trend_max": 66.0, "vol_mult_trend": 1.25, "atr_stop": 2.0, "atr_trail": 2.1, "be_trigger_pct": 0.9, "rsi_exit": 79.0},
    },
    "breakout_guard": {
        "label": "Breakout-Wachter",
        "overrides": {"adx_trend": 29.0, "adx_range": 24.0, "rsi_range_max": 36.0, "vol_mult_trend": 1.5, "atr_stop": 1.85, "atr_trail": 1.65, "be_trigger_pct": 0.85, "rsi_exit": 74.0},
    },
}

TOURNAMENT_BOTS = {
    "trend_rider": {
        "name": "Trend Rider",
        "kind": "tech",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_trend": 24.0,
            "rsi_trend_min": 38.0,
            "rsi_trend_max": 65.0,
            "vol_mult_trend": 1.2,
            "atr_trail": 1.8,
            "be_trigger_pct": 0.85,
            "rsi_exit": 77.0,
        },
    },
    "range_sniper": {
        "name": "Range Sniper",
        "kind": "tech",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_range": 23.0,
            "rsi_range_max": 35.0,
            "vol_mult_range": 1.05,
            "atr_stop": 1.5,
            "be_trigger_pct": 0.8,
            "be_lock_pct": 0.6,
        },
    },
    "safe_shield": {
        "name": "Strakke Stop",
        "kind": "tech",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_trend": 28.0,
            "vol_mult_trend": 1.45,
            "atr_stop": 1.35,
            "atr_trail": 1.3,
            "be_trigger_pct": 0.8,
            "be_lock_pct": 0.6,
            "rsi_exit": 72.0,
        },
    },
    "news_guard": {
        "name": "Nieuws-Schild",
        "kind": "news_guard",
        "params": {
            **DEFAULT_PARAMS_V2,
            "atr_stop": 1.5,
            "atr_trail": 1.4,
            "be_trigger_pct": 0.85,
        },
    },
    "news_surfer": {
        "name": "Nieuws-Surfer",
        "kind": "news_surfer",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_trend": 22.0,
            "rsi_trend_min": 36.0,
            "rsi_trend_max": 67.0,
            "atr_trail": 1.75,
            "be_trigger_pct": 0.85,
            "rsi_exit": 76.0,
        },
    },
}

PARAM_BOUNDS_V2 = {
    "adx_trend": (20.0, 40.0, float),
    "adx_range": (10.0, 26.0, float),
    "rsi_trend_min": (30.0, 55.0, float),
    "rsi_trend_max": (55.0, 75.0, float),
    "vol_mult_trend": (0.9, 3.0, float),
    "rsi_range_max": (15.0, 40.0, float),
    "vol_mult_range": (0.8, 3.0, float),
    "atr_stop": (1.0, 4.0, float),
    "atr_trail": (1.0, 4.0, float),
    "be_trigger_pct": (0.8, 3.0, float),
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


def today_str():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _csv(name, default):
    return [m.strip().upper() for m in os.getenv(name, default).split(",") if m.strip()]


def _bool(name, default):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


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


def adx(df, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df, p):
    df = df.copy()
    df["ema_f"] = ema(df["close"], p["ema_fast"])
    df["ema_s"] = ema(df["close"], p["ema_slow"])
    df["rsi"] = rsi(df["close"], p["rsi_period"])
    df["atr"] = atr(df, p["atr_period"])
    return df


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


def sanitize_params(raw):
    if raw.get("engine") == V2_ENGINE:
        out = dict(DEFAULT_PARAMS_V2)
        for k, (lo, hi, typ) in PARAM_BOUNDS_V2.items():
            if k in raw:
                try:
                    out[k] = typ(min(max(float(raw[k]), lo), hi))
                except (TypeError, ValueError):
                    pass
        if out["rsi_trend_min"] >= out["rsi_trend_max"]:
            out["rsi_trend_max"] = min(75.0, out["rsi_trend_min"] + 15.0)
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


def classify(adx_v, uptrend, breaker, close, ema20, rsi_v, vol, vsma, bbl, p, breadth_pct=None):
    if breaker:
        return "PAUSE", f"Breaker: {breaker}", False
    if not uptrend:
        return "PAUSE", "4H geen uptrend", False

    trend_adx_req = float(p["adx_trend"])
    trend_vol_mult = float(p["vol_mult_trend"])
    range_adx_req = float(p["adx_range"])
    range_rsi_max = float(p["rsi_range_max"])

    if breadth_pct is not None and breadth_pct > 0:
        if breadth_pct < 20.0:
            trend_adx_req += 5.0
            trend_vol_mult = round(trend_vol_mult * 1.35, 2)
            range_adx_req = min(28.0, range_adx_req + 4.0)
            range_rsi_max = min(40.0, range_rsi_max + 3.5)
        elif breadth_pct < 30.0:
            trend_adx_req += 3.5
            trend_vol_mult = round(trend_vol_mult * 1.25, 2)
            range_adx_req = min(27.0, range_adx_req + 3.0)
            range_rsi_max = min(40.0, range_rsi_max + 2.5)
        elif breadth_pct < 38.0:
            trend_adx_req += 2.0
            trend_vol_mult = round(trend_vol_mult * 1.15, 2)
            range_adx_req = min(26.0, range_adx_req + 2.0)
            range_rsi_max = min(40.0, range_rsi_max + 2.0)
        elif breadth_pct >= 60.0:
            trend_adx_req = max(18.0, trend_adx_req - 1.5)
            trend_vol_mult = round(max(0.8, trend_vol_mult * 0.92), 2)

    if adx_v >= trend_adx_req:
        reasons = []
        if not (close > ema20):
            reasons.append("koers <= EMA20")
        if not (p["rsi_trend_min"] <= rsi_v <= p["rsi_trend_max"]):
            reasons.append(f"RSI {rsi_v:.1f} buiten {p['rsi_trend_min']:.0f}-{p['rsi_trend_max']:.0f}")
        if not (vsma and vol >= trend_vol_mult * vsma):
            reasons.append("volume te laag voor trend")
        ok = len(reasons) == 0
        return "TREND", ("Klaar voor trend-instap" if ok else ", ".join(reasons)), bool(ok)
    if adx_v < range_adx_req:
        reasons = []
        if not (close <= bbl):
            reasons.append("koers boven onder-Bollinger")
        if not (rsi_v <= range_rsi_max):
            reasons.append(f"RSI {rsi_v:.1f} > {range_rsi_max:.0f}")
        if not (vsma and vol >= p["vol_mult_range"] * vsma):
            reasons.append("volume te laag voor dip")
        ok = len(reasons) == 0
        return "RANGE", ("Klaar voor range-dip" if ok else ", ".join(reasons)), bool(ok)
    return "PAUSE", f"ADX {adx_v:.1f} tussen range ({range_adx_req:.0f}) en trend ({trend_adx_req:.0f})", False


def metrics(trades, size_pct, capital, extra_slippage_pct=0.0):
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
    pnl = [(r - extra_slippage_pct / 100) * size for _, r in trades]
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
    out, pos, pending = [], None, None
    sub = df.copy()
    sub["btc_drop"] = sub["btc_drop"].fillna(0.0)
    rows = sub.dropna(subset=["adx", "atr_avg", "vsma", "bbl", "h4c", "h4e50"]).itertuples()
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


def simulate_portfolio_v2(data, p, capital, size_pct, max_positions, start_ts=None, end_ts=None):
    events = []
    for m, d in data.items():
        sub = d.copy()
        sub["btc_drop"] = sub["btc_drop"].fillna(0.0)
        if start_ts is not None:
            sub = sub[sub["ts"] >= start_ts]
        if end_ts is not None:
            sub = sub[sub["ts"] < end_ts]
        for r in sub.dropna(subset=["adx", "atr_avg", "vsma", "bbl", "h4c", "h4e50"]).itertuples():
            events.append((int(r.ts), m, r))
    events.sort(key=lambda x: (x[0], x[1]))

    cash = float(capital)
    positions = {}
    pending = {}
    cooldown_until = {}
    closed_pnls = []
    wins = 0
    eq_curve = [float(capital)]

    for ts, m, r in events:
        if m in pending and m not in positions and len(positions) < max_positions:
            if ts >= cooldown_until.get(m, 0):
                order_amt = max(6.0, capital * size_pct / 100.0)
                total_cost = order_amt * (1.0 + FEE + 0.0005)
                if cash >= total_cost and r.open > 0:
                    e = float(r.open)
                    qty = order_amt / e
                    cash -= total_cost
                    atr_v, reg = pending[m]
                    positions[m] = {
                        "entry": e,
                        "qty": qty,
                        "stop": e - p["atr_stop"] * atr_v,
                        "hi": e,
                        "regime": reg,
                    }
        pending.pop(m, None)

        if m in positions:
            pos = positions[m]
            e = pos["entry"]
            if r.low <= pos["stop"]:
                px = min(pos["stop"], r.open)
                proceeds = pos["qty"] * px * (1.0 - FEE - 0.0005)
                cost = pos["qty"] * e * (1.0 + FEE + 0.0005)
                pnl = proceeds - cost
                cash += proceeds
                closed_pnls.append(pnl)
                if pnl > 0:
                    wins += 1
                else:
                    cooldown_until[m] = ts + 4 * 3600_000
                del positions[m]
            else:
                pos["hi"] = max(pos["hi"], r.high)
                if r.high >= e * (1 + p["be_trigger_pct"] / 100):
                    pos["stop"] = max(pos["stop"], e * (1 + p["be_lock_pct"] / 100))
                pos["stop"] = max(pos["stop"], pos["hi"] - p["atr_trail"] * r.atr)
                locked = r.close >= e * (1 + p["be_lock_pct"] / 100)
                if r.rsi >= p["rsi_exit"] or (pos["regime"] == "RANGE" and r.close >= r.bbm and locked):
                    proceeds = pos["qty"] * r.close * (1.0 - FEE - 0.0005)
                    cost = pos["qty"] * e * (1.0 + FEE + 0.0005)
                    pnl = proceeds - cost
                    cash += proceeds
                    closed_pnls.append(pnl)
                    if pnl > 0:
                        wins += 1
                    del positions[m]

        breaker = "breaker" if (r.atr_pct > 2.5 * r.atr_avg or r.btc_drop < -1.5) else ""
        reg, _, ok = classify(r.adx, r.h4c > r.h4e50, breaker, r.close, r.ema20, r.rsi, r.volume, r.vsma, r.bbl, p)
        if ok and m not in positions and ts >= cooldown_until.get(m, 0):
            pending[m] = (float(r.atr), reg)

        open_val = sum(pos["qty"] * float(r.close) if km == m else pos["qty"] * pos["entry"] for km, pos in positions.items())
        eq_curve.append(cash + open_val)

    n = len(closed_pnls)
    peak, mdd = float(capital), 0.0
    for eq in eq_curve:
        peak = max(peak, eq)
        mdd = min(mdd, (eq - peak) / peak if peak else 0.0)
    gw = sum(x for x in closed_pnls if x > 0)
    gl = -sum(x for x in closed_pnls if x < 0)
    tot_pnl = sum(closed_pnls)
    return {
        "trades": n,
        "win_rate": round(wins / n * 100, 1) if n else 0.0,
        "max_dd_pct": round(mdd * 100, 2),
        "profit_factor": round(gw / gl, 2) if gl else None,
        "net_pnl_eur": round(tot_pnl, 2),
        "net_pnl_pct": round(tot_pnl / capital * 100, 2) if capital else 0.0,
    }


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
        self.ntfy_topic = os.getenv("NTFY_TOPIC", "").strip()
        self.ntfy_server = os.getenv("NTFY_SERVER", "https://ntfy.sh").strip().rstrip("/")
        self.default_markets = _csv(
            "DEFAULT_MARKETS",
            "BTC-EUR,ETH-EUR,SOL-EUR,XRP-EUR,ADA-EUR,LINK-EUR,AVAX-EUR,DOT-EUR,SUI-EUR",
        )
        self.auto_detect = _bool("AUTO_DETECT_HOLDINGS", "true")
        self.excluded = set(_csv("EXCLUDED_MARKETS", "SHIB-EUR"))
        self.scan_all_eur = _bool("SCAN_ALL_EUR_MARKETS", "true")
        self.scan_workers = max(2, min(8, int(os.getenv("SCAN_WORKERS", "4"))))
        self.scan_batch_size = max(10, min(40, int(os.getenv("SCAN_BATCH_SIZE", "15"))))
        self.markets_cache_ttl = max(120, int(os.getenv("MARKETS_CACHE_TTL_SEC", "600")))
        self.h4_cache_ttl = max(120, int(os.getenv("H4_CACHE_TTL_SEC", "1800")))
        self.scan_interval = max(60, int(os.getenv("SCAN_INTERVAL_SEC", "240")))
        self.news_interval_sec = max(300, int(os.getenv("NEWS_INTERVAL_SEC", "900")))
        self.auto_trade = _bool("AUTO_TRADE_ENABLED", "true")
        self.auto_ai_every_n_trades = max(1, int(os.getenv("AUTO_AI_EVERY_N_TRADES", "2")))
        self.auto_ai_interval_sec = max(900, int(os.getenv("AUTO_AI_INTERVAL_SEC", "3600")))
        self.auto_ai_batch_count = max(1, min(4, int(os.getenv("AUTO_AI_BATCH_COUNT", "2"))))
        self.auto_factory_enabled = _bool("AUTO_FACTORY_ENABLED", "true")
        self.auto_factory_interval_sec = max(900, int(os.getenv("AUTO_FACTORY_INTERVAL_SEC", "3600")))
        self.auto_factory_iterations = max(60, min(400, int(os.getenv("AUTO_FACTORY_ITERATIONS", "250"))))
        self.coin_stop_cooldown_sec = max(1800, int(os.getenv("COIN_STOP_COOLDOWN_SEC", "14400")))
        self.backtest_bars = max(1500, min(8000, int(os.getenv("BACKTEST_BARS", "6000"))))
        self._eur_markets_cache = (0.0, [])
        self._h4_cache = {}
        self._fng_cache = (0.0, None)
        self._fng_err_logged_at = 0.0
        self._news_last_fetch = 0.0
        self._coin_stop_times = {}
        self._factory_running = False
        self.last_scan = None
        self.last_signals = {}
        self.is_scanning = False
        self.scan_progress = ""
        self.log = []
        self.scan_log = []
        self.alerts = []
        self._last_alert_keys = {}
        self._scheduler_started = False
        self._stop_event = threading.Event()
        self._init_db()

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
            CREATE TABLE IF NOT EXISTS news_events(
              uid TEXT PRIMARY KEY,
              source TEXT,
              sphere TEXT,
              title TEXT,
              link TEXT,
              market TEXT,
              sentiment INTEGER,
              impact TEXT,
              published_at TEXT,
              fetched_at TEXT,
              fetched_ts REAL,
              ref_price REAL,
              ret_15m REAL,
              ret_1h REAL,
              ret_4h REAL
            );
            """)
            for table, col, typ in [
                ("trades", "highest_price", "REAL"),
                ("trades", "stop_price", "REAL"),
                ("trades", "regime", "TEXT"),
                ("trades", "fng_score", "INTEGER"),
                ("trades", "fng_label", "TEXT"),
                ("trades", "breadth_pct", "REAL"),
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
            self._init_tournament_state_locked(c)

    def _init_tournament_state_locked(self, c):
        row = c.execute("SELECT value FROM state WHERE key='tournament_bots'").fetchone()
        bots_state = json.loads(row["value"]) if row else {}
        per_bot = round(self.start_capital / len(TOURNAMENT_BOTS), 2)
        changed = not bool(row)
        for bot_id, cfg in TOURNAMENT_BOTS.items():
            if bot_id not in bots_state:
                bots_state[bot_id] = {
                    "id": bot_id,
                    "name": cfg["name"],
                    "cash": per_bot,
                    "day": today_str(),
                    "day_equity": per_bot,
                    "closed_trades": 0,
                    "wins": 0,
                    "realized_pnl": 0.0,
                    "cake_days": 0,
                    "last_cake_day": "",
                }
                changed = True
        if changed:
            c.execute("INSERT OR REPLACE INTO state VALUES('tournament_bots',?)", (json.dumps(bots_state),))
        if not c.execute("SELECT value FROM state WHERE key='tournament_positions'").fetchone():
            c.execute("INSERT OR REPLACE INTO state VALUES('tournament_positions',?)", ("{}",))

    def _get(self, key, default=None):
        with self._conn() as c:
            r = c.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def _set(self, key, value):
        with self.lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO state VALUES(?,?)", (key, str(value)))

    def _recent_logs(self, n=35):
        with self._conn() as c:
            rows = c.execute("SELECT ts,msg FROM logs ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [f"{r['ts']} {r['msg']}" for r in reversed(rows)]

    def _push_phone_notification(self, title, body):
        if not self.ntfy_topic:
            return
        url = f"{self.ntfy_server}/{self.ntfy_topic}"
        req = urllib.request.Request(
            url,
            data=body.encode("utf-8"),
            headers={
                "Title": title[:120],
                "Priority": "high",
                "Tags": "chart_with_upwards_trend,bell",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception:
            pass

    def _prune_stale_alerts_locked(self, open_markets):
        open_set = set(open_markets)
        self.alerts = [
            a for a in self.alerts
            if not (a.get("kind") == "sell_now" and a.get("market") and a.get("market") not in open_set)
        ]

    def notify(self, kind, market, title, message, cooldown_sec=900, push_phone=True):
        key = f"{kind}:{market}:{title}"
        now = time.time()
        with self.lock:
            prev = self._last_alert_keys.get(key, 0.0)
            if now - prev < cooldown_sec:
                return
            self._last_alert_keys[key] = now
            self.alerts = [
                a for a in self.alerts
                if not (a.get("kind") == kind and a.get("market") == market)
            ]
            entry = {
                "ts": now_iso(),
                "kind": kind,
                "market": market,
                "title": title,
                "message": message,
            }
            self.alerts.insert(0, entry)
            self.alerts = self.alerts[:12]
        if push_phone and self.ntfy_topic:
            threading.Thread(target=self._push_phone_notification, args=(title, message), daemon=True).start()

    def _say(self, msg):
        line = f"{now_iso()} {msg}"
        self.log.append(line)
        self.log = self.log[-60:]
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

    def _champion_seed_locked(self, c):
        """Bepaalt de beste huidige referentie-strategie ('active' of hoogste 'candidate' score) als evolutie-basis."""
        act = c.execute("SELECT version, params, score FROM strategies WHERE status='active' ORDER BY version DESC LIMIT 1").fetchone()
        best_cand = c.execute(
            "SELECT version, params, score FROM strategies WHERE status='candidate' ORDER BY score DESC, version DESC LIMIT 1"
        ).fetchone()
        act_p = sanitize_params(json.loads(act["params"])) if act else dict(DEFAULT_PARAMS_V2)
        act_score = float(act["score"]) if (act and act["score"] is not None) else -999.0
        if best_cand and best_cand["score"] is not None and float(best_cand["score"]) > act_score:
            return int(best_cand["version"]), sanitize_params(json.loads(best_cand["params"])), float(best_cand["score"])
        return (int(act["version"]) if act else 0), act_p, act_score

    def _analyze_archive_lessons_locked(self, c):
        """Vergelijkt sterke (active/candidate) versies met gearchiveerde ('archive') versies om lessen te extraheren."""
        good_rows = c.execute(
            "SELECT version, params, score, rationale FROM strategies WHERE status IN ('active','candidate') ORDER BY score DESC LIMIT 5"
        ).fetchall()
        arch_rows = c.execute(
            "SELECT version, params, score, rationale FROM strategies WHERE status='archive' ORDER BY version DESC LIMIT 12"
        ).fetchall()
        good_params = [sanitize_params(json.loads(r["params"])) for r in good_rows if r["params"]]
        bad_params = [sanitize_params(json.loads(r["params"])) for r in arch_rows if r["params"]]

        avoid_ranges = {}
        good_means = {}
        for k, (lo, hi, _) in PARAM_BOUNDS_V2.items():
            g_vals = [float(p[k]) for p in good_params if k in p]
            b_vals = [float(p[k]) for p in bad_params if k in p]
            if g_vals:
                good_means[k] = round(sum(g_vals) / len(g_vals), 2)
            if len(b_vals) >= 2:
                b_avg = sum(b_vals) / len(b_vals)
                g_avg = (sum(g_vals) / len(g_vals)) if g_vals else b_avg
                if abs(b_avg - g_avg) > 0.15 * (hi - lo):
                    avoid_ranges[k] = {"archive_avg": round(b_avg, 2), "winner_avg": round(g_avg, 2)}

        notes = []
        if "atr_trail" in avoid_ranges and avoid_ranges["atr_trail"]["archive_avg"] > avoid_ranges["atr_trail"]["winner_avg"]:
            notes.append("Te wijde atr_trail in archief zorgde voor teruggeven winsten.")
        if "adx_trend" in avoid_ranges and avoid_ranges["adx_trend"]["archive_avg"] < avoid_ranges["adx_trend"]["winner_avg"]:
            notes.append("Te lage adx_trend in archief leidde tot zwakke trend-instappen.")
        if "be_trigger_pct" in avoid_ranges and avoid_ranges["be_trigger_pct"]["archive_avg"] > avoid_ranges["be_trigger_pct"]["winner_avg"]:
            notes.append("Te trage break-even trigger in archief liet trades te vaak naar stop zakken.")
        if not notes:
            notes.append("Bouw voort op kampioen-parameters en vermijd grote afwijkingen richting archief-gemiddelden.")

        return {
            "archive_count": len(arch_rows),
            "winner_count": len(good_params),
            "winner_means": good_means,
            "avoid_ranges": avoid_ranges,
            "lessons": notes,
        }

    def _classify_news_item(self, title, default_sphere, valid_markets):
        low = title.lower()
        words = set(re.findall(r"[a-z0-9]+", low))

        best_sphere = default_sphere
        best_hits = 0
        for sp, kws in SPHERE_KEYWORDS.items():
            hits = sum(1 for kw in kws if kw in low)
            if hits > best_hits:
                best_hits = hits
                best_sphere = sp

        pos_hits = sum(1 for w in POSITIVE_WORDS if w in low)
        neg_hits = sum(1 for w in NEGATIVE_WORDS if w in low)
        raw_score = pos_hits - neg_hits
        sentiment = max(-2, min(2, raw_score))
        impact = "HOOG" if (abs(raw_score) >= 2 or best_hits >= 2) else "NORMAAL"

        matched_market = "BTC-EUR"
        for alias, sym in COIN_ALIASES.items():
            if alias.lower() in words and f"{sym}-EUR" in valid_markets:
                matched_market = f"{sym}-EUR"
                break
        if matched_market == "BTC-EUR":
            for m in valid_markets:
                sym = m.split("-")[0].lower()
                if len(sym) >= 3 and sym in words:
                    matched_market = m
                    break

        return best_sphere, matched_market, sentiment, impact

    def refresh_news(self, force=False):
        now = time.time()
        if not force and (now - self._news_last_fetch) < self.news_interval_sec:
            return
        self._news_last_fetch = now
        valid_markets = set(self.scan_markets())
        new_count = 0

        for feed in NEWS_FEEDS:
            try:
                req = urllib.request.Request(feed["url"], headers={"User-Agent": "bitvavo-news-radar/1.0"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    xml_bytes = r.read()
                root = ET.fromstring(xml_bytes)
                items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
                for item in items[:10]:
                    title_el = item.find("title")
                    if title_el is None:
                        title_el = item.find("{http://www.w3.org/2005/Atom}title")
                    title = (title_el.text or "").strip() if title_el is not None else ""
                    if not title:
                        continue
                    link_el = item.find("link")
                    if link_el is None:
                        link_el = item.find("{http://www.w3.org/2005/Atom}link")
                    link = ""
                    if link_el is not None:
                        link = (link_el.text or link_el.attrib.get("href") or "").strip()
                    pub_el = item.find("pubDate")
                    if pub_el is None:
                        pub_el = item.find("{http://www.w3.org/2005/Atom}updated")
                    pub_raw = (pub_el.text or "").strip() if pub_el is not None else ""
                    try:
                        pub_iso = parsedate_to_datetime(pub_raw).astimezone(timezone.utc).isoformat(timespec="seconds") if pub_raw else now_iso()
                    except Exception:
                        pub_iso = now_iso()

                    uid = hashlib.sha256(f"{feed['source']}:{title}".encode("utf-8")).hexdigest()[:24]
                    sphere, market, sentiment, impact = self._classify_news_item(title, feed["default_sphere"], valid_markets)

                    with self.lock, self._conn() as c:
                        exists = c.execute("SELECT 1 FROM news_events WHERE uid=?", (uid,)).fetchone()
                        if not exists:
                            c.execute(
                                "INSERT INTO news_events(uid,source,sphere,title,link,market,sentiment,impact,"
                                "published_at,fetched_at,fetched_ts) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                                (uid, feed["source"], sphere, title, link, market, sentiment, impact, pub_iso, now_iso(), now),
                            )
                            new_count += 1
                            if impact == "HOOG" and sentiment <= -2:
                                self.notify(
                                    "news_risk",
                                    market,
                                    f"NIEUWS-RISICO ({sphere}): {market}",
                                    f"[{feed['source']}] {title}",
                                    cooldown_sec=1800,
                                )
            except Exception:
                continue

        if new_count:
            self._say(f"Nieuwsradar bijgewerkt: {new_count} nieuwe berichten ingelezen")

    def _evaluate_news_outcomes_locked(self, prices):
        if not prices:
            return
        now = time.time()
        with self._conn() as c:
            rows = c.execute(
                "SELECT uid,market,fetched_ts,ref_price,ret_15m,ret_1h,ret_4h "
                "FROM news_events WHERE fetched_ts >= ? AND (ret_4h IS NULL OR ref_price IS NULL)",
                (now - 72 * 3600,),
            ).fetchall()
            for r in rows:
                m = r["market"]
                cur_px = prices.get(m)
                if not cur_px:
                    continue
                ref_px = r["ref_price"]
                age = now - float(r["fetched_ts"] or now)
                if ref_px is None:
                    c.execute("UPDATE news_events SET ref_price=? WHERE uid=?", (cur_px, r["uid"]))
                    continue
                ret_pct = round((cur_px / float(ref_px) - 1) * 100, 3)
                if r["ret_15m"] is None and age >= 900:
                    c.execute("UPDATE news_events SET ret_15m=? WHERE uid=?", (ret_pct, r["uid"]))
                if r["ret_1h"] is None and age >= 3600:
                    c.execute("UPDATE news_events SET ret_1h=? WHERE uid=?", (ret_pct, r["uid"]))
                if r["ret_4h"] is None and age >= 14400:
                    c.execute("UPDATE news_events SET ret_4h=? WHERE uid=?", (ret_pct, r["uid"]))

    def get_news_overview(self):
        now = time.time()
        with self._conn() as c:
            recent_rows = [
                dict(r)
                for r in c.execute(
                    "SELECT uid,source,sphere,title,link,market,sentiment,impact,published_at,fetched_at,fetched_ts,"
                    "ret_15m,ret_1h,ret_4h FROM news_events ORDER BY fetched_ts DESC LIMIT 30"
                ).fetchall()
            ]
            active_rows = [
                dict(r)
                for r in c.execute(
                    "SELECT sphere,market,sentiment,impact,fetched_ts,ret_15m,ret_1h,ret_4h FROM news_events WHERE fetched_ts >= ?",
                    (now - 6 * 3600,),
                ).fetchall()
            ]
            study_rows = [
                dict(r)
                for r in c.execute(
                    "SELECT sphere,sentiment,ret_15m,ret_1h,ret_4h FROM news_events WHERE fetched_ts >= ?",
                    (now - 14 * 86400,),
                ).fetchall()
            ]

        sphere_summary = []
        active_by_sphere = {}
        coin_boost = {}
        coin_risk = set()

        for sp in SPHERES:
            sp_act = [r for r in active_rows if r["sphere"] == sp]
            weighted_sum = 0.0
            weight_tot = 0.0
            for r in sp_act:
                age_h = max(0.0, (now - float(r.get("fetched_ts") or now)) / 3600.0)
                decay = 1.0 if age_h <= 2.0 else (0.6 if age_h <= 4.0 else 0.35)
                if r.get("impact") == "HOOG":
                    decay *= 1.25
                weighted_sum += float(r["sentiment"] or 0) * decay
                weight_tot += decay
            avg_sent = round(weighted_sum / weight_tot, 2) if weight_tot > 0 else 0.0
            active_by_sphere[sp] = avg_sent

            sp_study = [r for r in study_rows if r["sphere"] == sp]
            measured_1h = [r for r in sp_study if r["ret_1h"] is not None and r["sentiment"] != 0]
            hits = sum(
                1 for r in measured_1h
                if (r["sentiment"] > 0 and r["ret_1h"] > 0) or (r["sentiment"] < 0 and r["ret_1h"] < 0)
            )
            hit_rate = round(hits / len(measured_1h) * 100, 1) if measured_1h else None
            avg_1h = round(sum(r["ret_1h"] for r in measured_1h) / len(measured_1h), 2) if measured_1h else None
            worst_1h = round(min((r["ret_1h"] for r in measured_1h), default=0.0), 2) if measured_1h else None

            sphere_summary.append({
                "sphere": sp,
                "active_count": len(sp_act),
                "sentiment_6h": avg_sent,
                "samples_14d": len(sp_study),
                "measured_1h": len(measured_1h),
                "hit_rate_1h": hit_rate,
                "avg_move_1h_pct": avg_1h,
                "worst_move_1h_pct": worst_1h,
            })

        for r in active_rows:
            m = r["market"]
            age_h = max(0.0, (now - float(r.get("fetched_ts") or now)) / 3600.0)
            fresh_mult = 1.0 if age_h <= 2.0 else 0.5
            if r["sentiment"] > 0:
                coin_boost[m] = round(coin_boost.get(m, 0.0) + float(r["sentiment"]) * fresh_mult, 2)
            elif r["sentiment"] <= -2 or (r["sphere"] == "Protocol & Exploits" and r["sentiment"] < 0 and age_h <= 4.0):
                coin_risk.add(m)

        return {
            "spheres": sphere_summary,
            "items": recent_rows,
            "active_by_sphere": active_by_sphere,
            "coin_boost": coin_boost,
            "coin_risk": sorted(coin_risk),
            "macro_risk_off": active_by_sphere.get("Macro & Rente", 0.0) <= -0.6,
        }

    def get_sentiment_context(self):
        now = time.time()
        ts, cached = self._fng_cache
        fng = cached
        if not fng or now - ts > 3600:
            try:
                raw = self._http(FNG_API, retries=1, timeout=6)
                items = raw.get("data") or []
                if items:
                    cur = items[0]
                    prev = items[1] if len(items) > 1 else cur
                    val = int(cur.get("value", 50))
                    prev_val = int(prev.get("value", val))
                    fng = {
                        "score": val,
                        "label": str(cur.get("value_classification", "Neutral")),
                        "delta": val - prev_val,
                    }
                    self._fng_cache = (now, fng)
            except Exception as e:
                if now - self._fng_err_logged_at > 1800:
                    self._fng_err_logged_at = now
                    self._say(f"Fear & Greed tijdelijk niet bereikbaar (fallback actief): {e}")
                if not fng:
                    fng = {"score": 50, "label": "Neutral", "delta": 0}

        valid = [s for s in self.last_signals.values() if isinstance(s, dict) and "price" in s]
        total = len(valid)
        uptrend_cnt = sum(1 for s in valid if s.get("trend_4h"))
        trend_cnt = sum(1 for s in valid if s.get("regime") == "TREND")
        range_cnt = sum(1 for s in valid if s.get("regime") == "RANGE")
        breadth_pct = round(uptrend_cnt / total * 100, 1) if total else 0.0

        score = fng["score"]
        if score <= 24:
            stance = "Extreme Fear: defensief op breakouts, alert op range-dips"
            trail_mult, rsi_exit_shift = 0.88, -2.5
        elif score <= 44:
            stance = "Fear: selectief instappen bij 4H-uptrend bevestiging"
            trail_mult, rsi_exit_shift = 0.95, 0.0
        elif score <= 55:
            stance = "Neutraal: standaard regime-regels actief"
            trail_mult, rsi_exit_shift = 1.00, 0.0
        elif score <= 74:
            stance = "Greed (positief momentum): winsten laten doorlopen"
            trail_mult, rsi_exit_shift = 1.12, 2.0
        else:
            stance = "Extreme Greed (oververhitting): winsten sneller beschermen"
            trail_mult, rsi_exit_shift = 0.85, -3.0

        return {
            "fng_score": score,
            "fng_label": fng["label"],
            "fng_delta": fng["delta"],
            "breadth_pct": breadth_pct,
            "uptrend_count": uptrend_cnt,
            "scanned_count": total,
            "trend_count": trend_cnt,
            "range_count": range_cnt,
            "stance": stance,
            "trail_mult": trail_mult,
            "rsi_exit_shift": rsi_exit_shift,
        }

    @staticmethod
    def _http(url, retries=2, timeout=8):
        req = urllib.request.Request(url, headers={"User-Agent": "trading-engine/2.0"})
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise
            except Exception:
                if attempt < retries:
                    time.sleep(0.25 * (attempt + 1))
                    continue
                raise

    def candles(self, market, limit=100, interval="15m", end=None):
        url = f"{API}/{market}/candles?interval={interval}&limit={limit}" + (f"&end={end}" if end else "")
        df = pd.DataFrame(self._http(url, retries=1, timeout=8), columns=["ts", "open", "high", "low", "close", "volume"])
        df = df.astype({"ts": "int64", "open": float, "high": float, "low": float, "close": float, "volume": float})
        return df.sort_values("ts").reset_index(drop=True)

    def _cached_4h_row(self, market):
        now = time.time()
        with self.lock:
            entry = self._h4_cache.get(market)
        if entry and now - entry[0] < self.h4_cache_ttl:
            return entry[1]
        d4 = add_4h_indicators(self.candles(market, 60, "4h"))
        h4 = d4.iloc[-2]
        row = {
            "trend_4h": bool(h4.close > h4.ema50),
            "ema50_4h": round(float(h4.ema50), 4),
            "ema200_4h": round(float(h4.ema200), 4),
        }
        with self.lock:
            self._h4_cache[market] = (now, row)
        return row

    def history(self, market, interval, total):
        frames, end = [], None
        while sum(len(f) for f in frames) < total:
            df = self.candles(market, min(1000, total - sum(len(f) for f in frames)), interval, end)
            if df.empty:
                break
            frames.append(df)
            end = int(df["ts"].iloc[0]) - 1
            if len(df) < 1000:
                break
        if not frames:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
        out = pd.concat(frames).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        return out.tail(total).reset_index(drop=True)

    def _client(self):
        from python_bitvavo_api.bitvavo import Bitvavo

        return Bitvavo({"APIKEY": os.getenv("BITVAVO_API_KEY", ""), "APISECRET": os.getenv("BITVAVO_API_SECRET", "")})

    def _all_eur_markets(self):
        now = time.time()
        ts, cached = self._eur_markets_cache
        if cached and now - ts < self.markets_cache_ttl:
            return [m for m in cached if m not in self.excluded and "SHIB" not in m]
        try:
            raw = self._http(f"{API}/markets", retries=2, timeout=10)
            found = sorted({
                str(item.get("market", "")).upper()
                for item in raw
                if str(item.get("market", "")).upper().endswith("-EUR")
                and "SHIB" not in str(item.get("market", "")).upper()
                and str(item.get("status", "")).lower() in ("trading", "")
            })
            if found:
                self._eur_markets_cache = (now, found)
                return [m for m in found if m not in self.excluded]
        except Exception as e:
            self._say(f"Kon alle EUR-markten niet ophalen: {e}")
        return [m for m in self.default_markets if m not in self.excluded]

    def _top_liquid_eur_markets(self, limit=25):
        candidates = set(self._all_eur_markets())
        try:
            tickers = self._http(f"{API}/ticker/24h", retries=1, timeout=10)
            scored = []
            for item in tickers:
                m = str(item.get("market", "")).upper()
                if m not in candidates or m in self.excluded or "SHIB" in m:
                    continue
                last_px = float(item.get("last") or 0.0)
                vol_base = float(item.get("volume") or 0.0)
                vol_eur = vol_base * last_px if last_px > 0 else vol_base
                scored.append((vol_eur, m))
            scored.sort(reverse=True)
            ordered = [m for _, m in scored]
            for m in self.default_markets:
                if m in candidates and m not in ordered:
                    ordered.append(m)
            return ordered[:limit]
        except Exception:
            priority = [m for m in self.default_markets if m in candidates]
            extras = [m for m in sorted(candidates) if m not in priority]
            return (priority + extras)[:limit]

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

    def open_trades(self):
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM trades WHERE status='open'")]

    def cash(self):
        return float(self._get("cash", self.start_capital))

    def equity(self, prices=None):
        prices = prices or {}
        return self.cash() + sum(t["qty"] * prices.get(t["market"], t["entry_price"]) for t in self.open_trades())

    def _sync_day_equity(self, eq):
        today = today_str()
        with self.lock, self._conn() as c:
            cur_day_row = c.execute("SELECT value FROM state WHERE key='day'").fetchone()
            cur_eq_row = c.execute("SELECT value FROM state WHERE key='day_equity'").fetchone()
            cur_day = cur_day_row["value"] if cur_day_row else None
            if cur_day != today or not cur_eq_row:
                c.execute("INSERT OR REPLACE INTO state VALUES('day',?)", (today,))
                c.execute("INSERT OR REPLACE INTO state VALUES('day_equity',?)", (str(round(eq, 6)),))
                c.execute("INSERT OR REPLACE INTO state VALUES('halted','0')")
                return float(eq)
            return float(cur_eq_row["value"])

    def _update_tournament_locked(self, signals, news_ctx=None):
        bots = json.loads(self._get("tournament_bots", "{}") or "{}")
        positions = json.loads(self._get("tournament_positions", "{}") or "{}")
        if not bots:
            return
        news_ctx = news_ctx or self.get_news_overview()
        coin_risk = set(news_ctx.get("coin_risk") or [])
        coin_boost = news_ctx.get("coin_boost") or {}
        macro_risk_off = bool(news_ctx.get("macro_risk_off"))

        today = today_str()
        per_bot_cap = self.start_capital / len(TOURNAMENT_BOTS)
        order_size = max(self.min_order, per_bot_cap * 0.15)
        events = []

        for bot_id, cfg in TOURNAMENT_BOTS.items():
            b = bots.setdefault(
                bot_id,
                {
                    "id": bot_id,
                    "name": cfg["name"],
                    "cash": per_bot_cap,
                    "day": today,
                    "day_equity": per_bot_cap,
                    "closed_trades": 0,
                    "wins": 0,
                    "realized_pnl": 0.0,
                    "cake_days": 0,
                    "last_cake_day": "",
                },
            )
            p = cfg["params"]
            kind = cfg.get("kind", "tech")
            b_pos = positions.setdefault(bot_id, {})

            for m in list(b_pos.keys()):
                pos = b_pos[m]
                sig = signals.get(m) or {}
                price = sig.get("price")
                if not price:
                    continue
                pos["hi"] = max(pos.get("hi", pos["entry"]), price)
                if price >= pos["entry"] * (1 + p["be_trigger_pct"] / 100):
                    pos["stop"] = max(pos["stop"], pos["entry"] * (1 + p["be_lock_pct"] / 100))
                trail_mult = 0.85 if (kind == "news_guard" and (m in coin_risk or macro_risk_off)) else 1.0
                pos["stop"] = max(pos["stop"], pos["hi"] - (p["atr_trail"] * trail_mult) * (sig.get("atr") or (price * 0.01)))
                rsi_v = sig.get("rsi") or 50.0
                force_news_exit = kind == "news_guard" and m in coin_risk
                if price <= pos["stop"] or rsi_v >= p["rsi_exit"] or force_news_exit:
                    reason = "news_shield_exit" if force_news_exit else ("rsi_take_profit" if rsi_v >= p["rsi_exit"] else "stop")
                    gross_proceeds = pos["qty"] * price
                    net_proceeds = gross_proceeds * (1.0 - FEE)
                    cost_basis = pos["qty"] * pos["entry"] * (1.0 + FEE)
                    pnl = net_proceeds - cost_basis
                    b["cash"] += net_proceeds
                    b["closed_trades"] += 1
                    b["realized_pnl"] = round(b.get("realized_pnl", 0.0) + pnl, 4)
                    if pnl > 0:
                        b["wins"] += 1
                    events.append(f"[{cfg['name']}] VERKOOP {m} @ {price:.4f} P&L €{pnl:+.2f} ({reason})")
                    del b_pos[m]

            if len(b_pos) < 2 and b["cash"] >= order_size * (1.0 + FEE):
                if kind == "news_guard" and macro_risk_off:
                    continue
                for m, sig in signals.items():
                    if m in b_pos or m in self.excluded or "price" not in sig:
                        continue
                    if kind == "news_guard" and m in coin_risk:
                        continue
                    reg = sig.get("regime", "")
                    if reg == "PAUSE":
                        continue
                    rsi_v, adx_v = sig.get("rsi"), sig.get("adx")
                    if rsi_v is None or adx_v is None:
                        continue
                    ok_trend = reg == "TREND" and adx_v >= p["adx_trend"] and p["rsi_trend_min"] <= rsi_v <= p["rsi_trend_max"]
                    ok_range = reg == "RANGE" and adx_v < p["adx_range"] and rsi_v <= p["rsi_range_max"]
                    if kind == "news_surfer":
                        has_catalyst = coin_boost.get(m, 0) > 0 or coin_boost.get("BTC-EUR", 0) >= 2
                        ok_entry = bool(sig.get("trend_4h")) and has_catalyst and (ok_trend or ok_range)
                    else:
                        ok_entry = ok_trend or ok_range
                    if ok_entry:
                        price = float(sig["price"])
                        atr_v = float(sig.get("atr") or (price * 0.01))
                        total_cost = order_size * (1.0 + FEE)
                        b["cash"] -= total_cost
                        b_pos[m] = {
                            "market": m,
                            "entry": price,
                            "qty": order_size / price,
                            "stop": price - p["atr_stop"] * atr_v,
                            "hi": price,
                            "regime": reg,
                        }
                        events.append(f"[{cfg['name']}] KOOP {m} @ {price:.4f} (€{order_size:.2f}, {reg})")
                        break

        standings = []
        for bot_id, cfg in TOURNAMENT_BOTS.items():
            b = bots[bot_id]
            b_pos = positions.get(bot_id, {})
            pos_val = 0.0
            open_details = []
            for m, pos in sorted(b_pos.items()):
                cur_px = (signals.get(m) or {}).get("price") or pos["entry"]
                pos_val += pos["qty"] * cur_px
                pnl_eur = round((cur_px * (1.0 - FEE) - pos["entry"] * (1.0 + FEE)) * pos["qty"], 2)
                open_details.append({"market": m, "pnl_eur": pnl_eur})
            eq = b["cash"] + pos_val
            if b.get("day") != today:
                b["day"] = today
                b["day_equity"] = eq
            day_eq = float(b.get("day_equity") or eq)
            day_pnl_pct = ((eq - day_eq) / day_eq * 100) if day_eq else 0.0
            standings.append({
                "id": bot_id,
                "name": cfg["name"],
                "kind": cfg.get("kind", "tech"),
                "equity": round(eq, 2),
                "day_pnl_pct": round(day_pnl_pct, 2),
                "open_count": len(b_pos),
                "open_markets": sorted(b_pos.keys()),
                "open_details": open_details,
                "closed_trades": b.get("closed_trades", 0),
                "wins": b.get("wins", 0),
                "cake_days": b.get("cake_days", 0),
            })

        standings.sort(key=lambda x: (x["day_pnl_pct"], x["equity"]), reverse=True)
        leader = standings[0] if standings else None
        if leader and bots[leader["id"]].get("last_cake_day") != today:
            bots[leader["id"]]["cake_days"] = bots[leader["id"]].get("cake_days", 0) + 1
            bots[leader["id"]]["last_cake_day"] = today
            leader["cake_days"] = bots[leader["id"]]["cake_days"]
            self._say(f"🎂 Dagkoploper/taartwinnaar: {leader['name']} ({leader['day_pnl_pct']:+.2f}%)")

        for s in standings:
            s["has_cake"] = bool(leader and s["id"] == leader["id"])

        for ev in events[:6]:
            self._say(ev)

        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO state VALUES('tournament_bots',?)", (json.dumps(bots),))
            c.execute("INSERT OR REPLACE INTO state VALUES('tournament_positions',?)", (json.dumps(positions),))
            c.execute("INSERT OR REPLACE INTO state VALUES('tournament_standings',?)", (json.dumps(standings),))

    def get_tournament_standings(self):
        try:
            return json.loads(self._get("tournament_standings", "[]") or "[]")
        except Exception:
            return []

    def _open(self, market, price, atr_v, version, p, equity, regime=None, sent=None, news_note=""):
        sent = sent or self.get_sentiment_context()
        order_notional = max(equity * self.position_pct / 100, self.min_order)
        total_cost = order_notional * (1.0 + FEE) if self.mode != "live" else order_notional
        if total_cost > self.cash() or order_notional < self.min_order:
            return None
        qty = order_notional / price
        if self.mode == "live":
            try:
                res = self._client().placeOrder(market, "buy", "market", {"amountQuote": f"{order_notional:.2f}"})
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
                "strategy_version,opened_at,regime,fng_score,fng_label,breadth_pct) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    market, "buy", self.mode, qty, price, stop, stop, price, take, "open",
                    version, now_iso(), regime, sent.get("fng_score"), sent.get("fng_label"), sent.get("breadth_pct"),
                ),
            )
        self._set("cash", self.cash() - total_cost)
        extra = f" · {news_note}" if news_note else ""
        msg = (
            f"KOOP {market} @ {price:.4f} (€{order_notional:.2f}) {regime or ''} "
            f"[F&G {sent.get('fng_score')} · breedte {sent.get('breadth_pct')}%{extra}]".strip()
        )
        self._say(msg)
        self.notify("buy", market, f"KOOP {market}", f"{msg} — stop rond {stop:.4f}", cooldown_sec=60)
        return True

    def _close(self, t, price, reason):
        if t["mode"] == "live":
            try:
                self._client().placeOrder(t["market"], "sell", "market", {"amount": f"{t['qty']:.8f}"})
            except Exception as e:
                self._say(f"Live verkoop fout {t['market']}: {e}")
                return
        fee_mult = 0.0 if t["mode"] == "live" else FEE
        proceeds = t["qty"] * price * (1.0 - fee_mult)
        cost_basis = t["qty"] * t["entry_price"] * (1.0 + fee_mult)
        pnl = proceeds - cost_basis
        with self.lock, self._conn() as c:
            c.execute(
                "UPDATE trades SET status='closed',exit_price=?,pnl_eur=?,closed_at=?,reason=? WHERE id=?",
                (price, pnl, now_iso(), reason, t["id"]),
            )
        if reason in ("stop", "trailing_stop") and pnl < 0:
            self._coin_stop_times[t["market"]] = time.time()
        self._set("cash", self.cash() + proceeds)
        with self.lock:
            self.alerts = [a for a in self.alerts if a.get("market") != t["market"]]
        msg = f"VERKOOP {t['market']} @ {price:.4f} P&L €{pnl:+.2f} ({reason})"
        self._say(msg)
        self.notify("sell", t["market"], f"VERKOCHT {t['market']}", msg, cooldown_sec=60)
        self._maybe_auto_ai(trigger="trades")

    def _check_sell_now_advice(self, t, s, stop, eff_rsi_exit, p):
        price = float(s["price"])
        entry = float(t["entry_price"])
        pnl_eur = price * (1.0 - FEE) * float(t["qty"]) - entry * (1.0 + FEE) * float(t["qty"])
        reasons = []
        if price <= stop * 1.004:
            reasons.append(f"dicht bij/onder stop (€{stop:.4f})")
        if (s.get("rsi") or 0) >= eff_rsi_exit:
            reasons.append(f"RSI {s.get('rsi')} >= {eff_rsi_exit:.1f}")
        if t.get("regime") == "RANGE" and s.get("_bbm") and price >= float(s["_bbm"]) and price >= entry * (1 + p["be_lock_pct"] / 100):
            reasons.append("Bollinger-midden bereikt met winstlock")
        if reasons:
            adv_text = " · ".join(reasons)
            msg = f"VERKOOP NU {t['market']} @ €{price:.4f} (P&L €{pnl_eur:+.2f}) — {adv_text}"
            self.notify("sell_now", t["market"], f"VERKOOP NU: {t['market']}", msg, cooldown_sec=900)
            return adv_text
        with self.lock:
            self.alerts = [
                a for a in self.alerts
                if not (a.get("kind") == "sell_now" and a.get("market") == t["market"])
            ]
        return ""

    def _maybe_auto_ai(self, trigger="periodic"):
        if not os.getenv("GEMINI_API_KEY"):
            return
        try:
            with self._conn() as c:
                closed_cnt = c.execute("SELECT COUNT(*) AS n FROM trades WHERE status='closed'").fetchone()["n"]
                cand_cnt = c.execute("SELECT COUNT(*) AS n FROM strategies WHERE status='candidate'").fetchone()["n"]
            if cand_cnt >= 6:
                return
            now = time.time()
            last_ai_at = int(self._get("last_ai_closed_count", "0"))
            last_ai_ts = float(self._get("last_ai_ts", "0") or 0)
            by_trades = closed_cnt >= last_ai_at + self.auto_ai_every_n_trades and closed_cnt > 0
            by_time = (now - last_ai_ts) >= self.auto_ai_interval_sec
            if by_trades or (trigger == "periodic" and by_time):
                self._set("last_ai_closed_count", closed_cnt)
                self._set("last_ai_ts", now)
                threading.Thread(target=self._safe_propose_ai, daemon=True).start()
        except Exception:
            pass

    def _maybe_auto_factory(self):
        if not self.auto_factory_enabled:
            return
        with self.lock:
            if self._factory_running:
                return
        try:
            now = time.time()
            last_ts = float(self._get("last_factory_ts", "0") or 0)
            if (now - last_ts) >= self.auto_factory_interval_sec:
                self._set("last_factory_ts", now)
                threading.Thread(
                    target=self.run_idea_factory,
                    kwargs={"iterations": self.auto_factory_iterations, "promote_best": True},
                    daemon=True,
                ).start()
        except Exception:
            pass

    def _safe_propose_ai(self):
        try:
            self.propose_ai_improvement(batch_count=self.auto_ai_batch_count)
        except Exception as e:
            self._say(f"Automatisch AI-voorstel mislukt: {e}")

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
            df = add_v2_indicators(self.candles(m, 100, "15m"))
            last = df.iloc[-1]
            price = float(last.close)
            atr_v = float(last.atr) if pd.notna(last.atr) and float(last.atr) > 0 else price * 0.01
            eq = self.equity({m: price})
            if not self._open(m, price, atr_v, version, p, eq, regime="MANUAL"):
                raise ValueError("Onvoldoende cash of ordergrootte onder minimum")
            return {"market": m, "price": price}

    def manual_sell(self, market):
        m = str(market).upper().strip()
        with self.lock:
            target = next((t for t in self.open_trades() if t["market"] == m), None)
            if not target:
                raise ValueError(f"Geen open positie gevonden voor {m}")
            sig_price = (self.last_signals.get(m) or {}).get("price")
            price = float(sig_price) if sig_price else float(self.candles(m, 5, "15m").iloc[-1].close)
            self._close(target, price, "manual_sell")
            return {"market": m, "price": price}

    def _analyze_legacy(self, m, p):
        df = add_indicators(self.candles(m, 100, "15m"), p)
        last = df.iloc[-1]
        bull = bool(last.ema_f > last.ema_s and p["rsi_min"] <= last.rsi <= p["rsi_max"])
        return {
            "price": float(last.close),
            "rsi": round(float(last.rsi), 1),
            "atr": round(float(last.atr), 4),
            "reason": "EMA bull + RSI OK" if bull else "Geen EMA/RSI setup",
            "signal": "KOOP" if bull else "WACHT",
            "_atr": float(last.atr),
            "_entry": bull,
            "_bear": bool(last.ema_f < last.ema_s),
        }

    def _btc_breaker(self):
        df = self.candles("BTC-EUR", 20, "15m")
        drop = (df["close"].iloc[-2] / df["close"].iloc[-6] - 1) * 100
        return f"BTC {drop:.1f}% in 1 uur" if drop < -1.5 else ""

    def _analyze_v2(self, m, p, btc_breaker, breadth_pct=None):
        d15 = add_v2_indicators(self.candles(m, 100, "15m"))
        h4 = self._cached_4h_row(m)
        c = d15.iloc[-2]
        price = float(d15.iloc[-1].close)
        breaker = btc_breaker or (f"ATR% {c.atr_pct:.2f} > 2.5x gemiddelde" if c.atr_pct > 2.5 * c.atr_avg else "")
        up = h4["trend_4h"]
        regime, reason, ok = classify(
            c.adx, up, breaker, c.close, c.ema20, c.rsi, c.volume, c.vsma, c.bbl, p, breadth_pct=breadth_pct
        )
        return {
            "price": price,
            "rsi": round(float(c.rsi), 1),
            "adx": round(float(c.adx), 1),
            "atr": round(float(c.atr), 4),
            "atr_pct": round(float(c.atr_pct), 2),
            "vol_ratio": round(float(c.volume / c.vsma), 2) if c.vsma else None,
            "trend_4h": up,
            "ema50_4h": h4["ema50_4h"],
            "ema200_4h": h4["ema200_4h"],
            "regime": regime,
            "reason": reason,
            "signal": "KOOP" if ok else ("PAUSE" if regime == "PAUSE" else "WACHT"),
            "_atr": float(c.atr),
            "_entry": ok,
            "_bbm": float(c.bbm),
        }

    def _manage_v2(self, t, s, p, sent=None):
        sent = sent or self.get_sentiment_context()
        e, price = t["entry_price"], s["price"]
        hi = max(t.get("highest_price") or e, price)
        stop = t.get("stop_price") or t["stop"]
        be_trig = min(float(p["be_trigger_pct"]), 0.85) if (sent.get("breadth_pct") or 50) < 25.0 else float(p["be_trigger_pct"])
        if price >= e * (1 + be_trig / 100):
            stop = max(stop, e * (1 + float(p["be_lock_pct"]) / 100))
        eff_trail = p["atr_trail"] * sent.get("trail_mult", 1.0)
        eff_rsi_exit = min(90.0, max(65.0, p["rsi_exit"] + sent.get("rsi_exit_shift", 0.0)))
        stop = max(stop, hi - eff_trail * s["atr"])
        with self.lock, self._conn() as c:
            c.execute("UPDATE trades SET highest_price=?, stop_price=? WHERE id=?", (hi, stop, t["id"]))
        if price <= stop:
            self._close(t, price, "trailing_stop" if stop > e else "stop")
        elif s["rsi"] >= eff_rsi_exit:
            self._close(t, price, "rsi_take_profit")
        elif t.get("regime") == "RANGE" and price >= s["_bbm"] and price >= e * (1 + p["be_lock_pct"] / 100):
            self._close(t, price, "bollinger_middle")
        else:
            self._check_sell_now_advice(t, s, stop, eff_rsi_exit, p)

    def _analyze_one(self, m, p, breaker, v2, breadth_pct=None):
        return self._analyze_v2(m, p, breaker, breadth_pct=breadth_pct) if v2 else self._analyze_legacy(m, p)

    def _heavy_loss_coins_locked(self):
        with self._conn() as c:
            rows = c.execute(
                "SELECT market, SUM(pnl_eur) AS tot_pnl, COUNT(*) AS cnt "
                "FROM trades WHERE status='closed' GROUP BY market"
            ).fetchall()
        return {
            r["market"]: float(r["tot_pnl"] or 0.0)
            for r in rows
            if float(r["tot_pnl"] or 0.0) <= -0.15 and int(r["cnt"] or 0) >= 1
        }

    def start_background_scan(self, source="manual"):
        with self.lock:
            if self.is_scanning:
                return False
            self.is_scanning = True
            self.scan_progress = "Starten..."

        def _runner():
            try:
                self.scan(source=source)
            finally:
                with self.lock:
                    self.is_scanning = False
                    self.scan_progress = ""

        threading.Thread(target=_runner, daemon=True).start()
        return True

    def start_scheduler(self):
        with self.lock:
            if self._scheduler_started:
                return
            self._scheduler_started = True

        def _loop():
            self._say(f"Autobot 24/7 actief (scan elke {self.scan_interval}s, auto_trade={self.auto_trade}, auto_factory={self.auto_factory_enabled})")
            try:
                self.ensure_v2_candidate()
            except Exception:
                pass
            while not self._stop_event.is_set():
                if self.auto_trade:
                    self.start_background_scan(source="auto")
                self._maybe_auto_factory()
                self._maybe_auto_ai(trigger="periodic")
                self._maybe_morning_snapshot()
                self._stop_event.wait(self.scan_interval)

        threading.Thread(target=_loop, daemon=True).start()

    def stop_scheduler(self):
        self._stop_event.set()

    def scan(self, source="manual"):
        with self.lock:
            self.is_scanning = True
            self.scan_log = []
            version, p = self.active_strategy()
            prev_breadth = self.get_sentiment_context().get("breadth_pct")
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
        total = len(target_markets)
        batch_size = self.scan_batch_size
        workers = min(self.scan_workers, batch_size)
        for idx in range(0, total, batch_size):
            done_cnt = min(idx + batch_size, total)
            self.scan_progress = f"{done_cnt}/{total}"
            batch = target_markets[idx : idx + batch_size]
            batch_results = {m: {"error": "timeout"} for m in batch}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(self._analyze_one, m, p, breaker, v2, prev_breadth): m
                    for m in batch
                }
                try:
                    for fut in as_completed(futures, timeout=25):
                        m = futures[fut]
                        try:
                            batch_results[m] = fut.result(timeout=2)
                        except Exception as e:
                            batch_results[m] = {"error": str(e)}
                except FuturesTimeoutError:
                    for fut, m in futures.items():
                        if not fut.done():
                            batch_results[m] = {"error": "batch timeout"}
            for m in batch:
                res = batch_results[m]
                signals[m] = res
                if "price" in res:
                    prices[m] = res["price"]
            with self.lock:
                self.last_signals = {m: {k: v for k, v in s.items() if not k.startswith("_")} for m, s in signals.items()}
            if done_cnt % 60 == 0 or done_cnt == total:
                self._say(f"Scan voortgang ({source}): {done_cnt}/{total} markten")
            if idx + batch_size < total:
                time.sleep(0.15)

        try:
            self.refresh_news(force=(source == "manual"))
        except Exception:
            pass

        with self.lock:
            self._evaluate_news_outcomes_locked(prices)
            news_ctx = self.get_news_overview()
            coin_risk = set(news_ctx.get("coin_risk") or [])
            coin_boost = news_ctx.get("coin_boost") or {}
            macro_risk_off = bool(news_ctx.get("macro_risk_off"))
            heavy_losses = self._heavy_loss_coins_locked()
            now_ts = time.time()

            for m, s in signals.items():
                if "price" not in s:
                    continue
                boost_val = float(coin_boost.get(m, 0.0) or 0.0)
                last_stop = self._coin_stop_times.get(m, 0.0)
                in_cooldown = (now_ts - last_stop) < self.coin_stop_cooldown_sec
                if m in coin_risk:
                    s["news_flag"] = "NIEUWS-RISICO"
                    if s.get("_entry"):
                        s["_entry"] = False
                        s["signal"] = "PAUSE"
                        s["reason"] = "Geblokkeerd door nieuws-risico op munt"
                elif m in heavy_losses:
                    s["news_flag"] = f"VERLIES-DRUK ({heavy_losses[m]:+.2f})"
                    if s.get("_entry") and boost_val < 2.0:
                        s["_entry"] = False
                        s["signal"] = "WACHT"
                        s["reason"] = f"Geblokkeerd door eerdere verliesdruk ({heavy_losses[m]:+.2f})"
                elif in_cooldown:
                    s["news_flag"] = "STOP-COOLDOWN"
                    if s.get("_entry"):
                        s["_entry"] = False
                        s["signal"] = "WACHT"
                        s["reason"] = "Tijdelijke rust na recente verlies-stop"
                elif macro_risk_off and s.get("regime") == "TREND":
                    s["news_flag"] = "MACRO RISK-OFF"
                elif boost_val > 0:
                    s["news_flag"] = f"NIEUWS +{boost_val:.1f}"
                else:
                    s["news_flag"] = "-"

            eq = self.equity(prices)
            day_eq = self._sync_day_equity(eq)
            sent = self.get_sentiment_context()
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
                if v2:
                    self._manage_v2(t, s, p, sent=sent)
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
                    if sent["breadth_pct"] < 15.0 and s.get("regime") == "TREND" and float(coin_boost.get(m, 0.0) or 0.0) < 1.5:
                        s["reason"] = "Zwakte-filter: TREND geblokkeerd bij breedte < 15%"
                        continue
                    if sent["fng_score"] >= 80 and (s.get("rsi") or 0) > (p["rsi_trend_max"] - 3):
                        s["reason"] = "Oververhit (F&G >= 80 & hoge RSI)"
                        continue
                    news_note = f"nieuws +{coin_boost[m]:.1f}" if coin_boost.get(m, 0.0) > 0 else ""
                    if self._open(m, s["price"], s["_atr"], version, p, eq, s.get("regime"), sent=sent, news_note=news_note):
                        open_m.add(m)
            current_open = [t["market"] for t in self.open_trades()]
            self._prune_stale_alerts_locked(current_open)
            clean_signals = {m: {k: v for k, v in s.items() if not k.startswith("_")} for m, s in signals.items()}
            self._update_tournament_locked(clean_signals, news_ctx=news_ctx)
            self.last_signals = clean_signals
            self.last_scan = now_iso()
            self.is_scanning = False
            self.scan_progress = ""
            buy_cnt = sum(1 for s in signals.values() if s.get("_entry"))
            self._say(
                f"Scan ({source}) klaar: {len(signals)} markten, {buy_cnt} signalen, "
                f"F&G {sent['fng_score']} ({sent['fng_label']}), breedte {sent['breadth_pct']}%"
            )
            return self.last_signals

    def _backtest_data(self, bars=None):
        bars = int(bars or self.backtest_bars)
        cache = getattr(self, "_bt_cache", None)
        if cache and cache[0] and (time.time() - cache[1]) < 1800 and cache[2] == bars:
            return cache[0]
        markets = self._top_liquid_eur_markets(limit=25)
        btc = self.history("BTC-EUR", "15m", bars)
        drop = pd.DataFrame({"ts": btc["ts"], "btc_drop": (btc["close"].pct_change(4) * 100)})
        data = {}
        for m in markets:
            try:
                d15 = btc if m == "BTC-EUR" else self.history(m, "15m", bars)
                if len(d15) < 120:
                    continue
                d4 = add_4h_indicators(self.history(m, "4h", max(300, bars // 12)))
                h4 = pd.DataFrame({"ts": d4["ts"] + 4 * 3600_000 - 15 * 60_000, "h4c": d4["close"], "h4e50": d4["ema50"]})
                d = add_v2_indicators(d15)
                d = pd.merge_asof(d.sort_values("ts"), h4.sort_values("ts"), on="ts")
                d = pd.merge_asof(d, drop.sort_values("ts"), on="ts")
                data[m] = d
            except Exception:
                continue
        if data:
            self._bt_cache = (data, time.time(), bars)
        return data

    def backtest_params(self, params, data=None, oos_frac=0.35):
        p = sanitize_params({**params, "engine": V2_ENGINE})
        data = data or self._backtest_data()
        t0 = min(d["ts"].iloc[0] for d in data.values())
        t1 = max(d["ts"].iloc[-1] for d in data.values())
        cut = int(t0 + (t1 - t0) * (1 - oos_frac))
        pre_oos_start = int(t0 + (cut - t0) * 0.5)
        trades = [t for m, d in data.items() for t in simulate_v2(d, p, m)]
        a, b = [t for t in trades if t[0] < cut], [t for t in trades if t[0] >= cut]
        recent_trades = [t for t in a if t[0] >= pre_oos_start]
        ins = metrics(a, self.position_pct, self.start_capital, extra_slippage_pct=0.05)
        oos = metrics(b, self.position_pct, self.start_capital, extra_slippage_pct=0.05)
        recent_m = metrics(recent_trades, self.position_pct, self.start_capital, extra_slippage_pct=0.05)

        pf_oos = simulate_portfolio_v2(
            data, p, self.start_capital, self.position_pct, self.max_positions, start_ts=cut
        )
        blended_oos = 0.55 * oos["net_pnl_pct"] + 0.25 * pf_oos["net_pnl_pct"] + 0.20 * recent_m["net_pnl_pct"]
        dd_ref = min(oos["max_dd_pct"], pf_oos["max_dd_pct"])
        score = blended_oos + 0.5 * dd_ref - (2.5 if pf_oos["trades"] < 6 else 0.0)
        return {
            "params": p,
            "in_sample": ins,
            "out_of_sample": oos,
            "recent_window": recent_m,
            "portfolio_oos": pf_oos,
            "score": round(score, 3),
            "markets": list(data),
            "fee_per_side_pct": FEE * 100,
            "days": round((t1 - t0) / 86400_000, 1),
        }

    def run_idea_factory(self, iterations=250, promote_best=True):
        """Evolueert vanaf de beste strategie, archiveert zwakkere versies en leert van archief-verschillen."""
        with self.lock:
            if self._factory_running:
                return self.get_idea_factory_state()
            self._factory_running = True
        try:
            iters = max(20, min(400, int(iterations or self.auto_factory_iterations)))
            data = self._backtest_data()
            with self.lock, self._conn() as c:
                _, seed_p, seed_score = self._champion_seed_locked(c)
                lessons = self._analyze_archive_lessons_locked(c)

            rng = random.Random(int(time.time()) // 30)
            results = []
            arch_keys = list(IDEA_ARCHETYPES.keys())
            for i in range(iters):
                arch_key = arch_keys[i % len(arch_keys)]
                arch = IDEA_ARCHETYPES[arch_key]
                candidate = dict(seed_p)
                for k, v in arch["overrides"].items():
                    candidate[k] = round(0.65 * float(seed_p.get(k, v)) + 0.35 * float(v), 2)
                for k, (lo, hi, typ) in PARAM_BOUNDS_V2.items():
                    if rng.random() < 0.45:
                        cur_val = float(candidate.get(k, (lo + hi) / 2))
                        span = (hi - lo) * 0.22
                        val = min(max(cur_val + rng.uniform(-span, span), lo), hi)
                        av = lessons.get("avoid_ranges", {}).get(k)
                        if av and abs(val - av["archive_avg"]) < abs(val - av["winner_avg"]):
                            val = min(max(av["winner_avg"] + rng.uniform(-span * 0.5, span * 0.5), lo), hi)
                        candidate[k] = typ(round(val, 2)) if typ is float else typ(round(val))
                candidate = sanitize_params({**candidate, "engine": V2_ENGINE})
                bt = self.backtest_params(candidate, data=data)
                oos = bt["out_of_sample"]
                ins = bt["in_sample"]
                rec = bt["recent_window"]
                pf_oos = bt["portfolio_oos"]
                robust = (
                    (pf_oos["trades"] >= 6)
                    and (pf_oos["max_dd_pct"] > -10.0)
                    and (oos["max_dd_pct"] > -12.0)
                    and (rec["net_pnl_pct"] >= -2.0)
                )
                results.append({
                    "id": f"IF-{i + 1:03d}",
                    "archetype": arch["label"],
                    "score": bt["score"],
                    "robust": robust,
                    "oos_pnl_pct": oos["net_pnl_pct"],
                    "oos_win_rate": oos["win_rate"],
                    "oos_dd_pct": oos["max_dd_pct"],
                    "oos_trades": oos["trades"],
                    "pf_oos_pnl_pct": pf_oos["net_pnl_pct"],
                    "pf_oos_dd_pct": pf_oos["max_dd_pct"],
                    "pf_oos_trades": pf_oos["trades"],
                    "recent_pnl_pct": rec["net_pnl_pct"],
                    "ins_pnl_pct": ins["net_pnl_pct"],
                    "params": candidate,
                })

            results.sort(key=lambda r: (1 if r["robust"] else 0, r["score"]), reverse=True)
            top_5 = results[:5]

            prev_state = {}
            try:
                prev_state = json.loads(self._get("idea_factory_state", "{}") or "{}")
            except Exception:
                prev_state = {}
            total_tested = int(prev_state.get("total_tested", 0)) + iters

            promoted_versions = []
            archived_versions = []
            champion_threshold = max(seed_score, -0.35)
            robust_top = [r for r in top_5 if r["robust"]][:2]

            with self.lock, self._conn() as c:
                for cand in robust_top:
                    bt_payload = json.dumps({"candidate": self.backtest_params(cand["params"], data=data)})
                    rat_txt = (
                        f"Idea Factory ({cand['archetype']}): PF-OOS {cand['pf_oos_pnl_pct']:+.2f}% ({cand['pf_oos_trades']}t), "
                        f"OOS {cand['oos_pnl_pct']:+.2f}%, Recent {cand['recent_pnl_pct']:+.2f}%"
                    )
                    beats_bar = promote_best and float(cand["score"]) >= champion_threshold
                    status_val = "candidate" if beats_bar else "archive"
                    if not beats_bar:
                        rat_txt = f"[ARCHIEF - onder drempel {champion_threshold:.2f}] {rat_txt}"
                    cur_ = c.execute(
                        "INSERT INTO strategies(params,status,source,score,backtest,rationale,created_at,label) VALUES(?,?,?,?,?,?,?,?)",
                        (
                            json.dumps(cand["params"]),
                            status_val,
                            "idea_factory",
                            cand["score"],
                            bt_payload,
                            rat_txt[:500],
                            now_iso(),
                            f"IF-{cand['archetype']}",
                        ),
                    )
                    if status_val == "candidate":
                        promoted_versions.append(cur_.lastrowid)
                    else:
                        archived_versions.append(cur_.lastrowid)

                cands = c.execute(
                    "SELECT version, score FROM strategies WHERE status='candidate' ORDER BY score DESC, version DESC"
                ).fetchall()
                for row in cands[2:]:
                    c.execute(
                        "UPDATE strategies SET status='archive', rationale = '[ARCHIEF - niet top-2 kandidaat] ' || COALESCE(rationale,'') WHERE version=?",
                        (row["version"],),
                    )
                    archived_versions.append(row["version"])

            best = top_5[0] if top_5 else None
            state_payload = {
                "last_run": now_iso(),
                "run_count": iters,
                "total_tested": total_tested,
                "archetypes_count": len(IDEA_ARCHETYPES),
                "top_5": top_5,
                "promoted_version": promoted_versions[0] if promoted_versions else None,
                "promoted_versions": promoted_versions,
                "archived_versions": archived_versions,
                "archive_lessons": lessons,
            }
            self._set("idea_factory_state", json.dumps(state_payload))
            self._say(
                f"Idea Factory klaar: {iters} getest (totaal {total_tested}), beste: {best['archetype']} "
                f"(PF-OOS {best['pf_oos_pnl_pct']:+.2f}%, score {best['score']})"
                + (f" -> kandidaat v{promoted_versions}" if promoted_versions else " -> opgeslagen in leer-archief")
            )
            return state_payload
        finally:
            with self.lock:
                self._factory_running = False

    def get_idea_factory_state(self):
        try:
            raw = json.loads(self._get("idea_factory_state", "{}") or "{}")
        except Exception:
            raw = {}
        return {
            "last_run": raw.get("last_run"),
            "run_count": raw.get("run_count", 0),
            "total_tested": raw.get("total_tested", 0),
            "archetypes": [v["label"] for v in IDEA_ARCHETYPES.values()],
            "top_5": raw.get("top_5", []),
            "promoted_version": raw.get("promoted_version"),
            "promoted_versions": raw.get("promoted_versions", []),
            "archived_versions": raw.get("archived_versions", []),
            "archive_lessons": raw.get("archive_lessons", {}),
        }

    def build_improvement_report(self):
        """Genereert een gestructureerd verbeterlog & diagnose-rapport voor code- en strategie-optimalisatie."""
        ver, p = self.active_strategy()
        sent = self.get_sentiment_context()
        news = self.get_news_overview()
        factory = self.get_idea_factory_state()
        with self._conn() as c:
            closed = [dict(r) for r in c.execute("SELECT * FROM trades WHERE status='closed' ORDER BY id DESC LIMIT 60")]
            candidates = [
                dict(r)
                for r in c.execute(
                    "SELECT version, label, source, score, rationale, created_at FROM strategies WHERE status='candidate' ORDER BY score DESC, version DESC LIMIT 3"
                ).fetchall()
            ]
            archived = [
                dict(r)
                for r in c.execute(
                    "SELECT version, label, source, score, rationale, created_at FROM strategies WHERE status='archive' ORDER BY version DESC LIMIT 8"
                ).fetchall()
            ]
            lessons = self._analyze_archive_lessons_locked(c)

        by_reason = {}
        by_market = {}
        for t in closed:
            rk = t.get("reason") or "onbekend"
            by_reason.setdefault(rk, {"count": 0, "pnl_eur": 0.0, "wins": 0})
            by_reason[rk]["count"] += 1
            by_reason[rk]["pnl_eur"] = round(by_reason[rk]["pnl_eur"] + float(t.get("pnl_eur") or 0.0), 2)
            if float(t.get("pnl_eur") or 0.0) > 0:
                by_reason[rk]["wins"] += 1

            mk = t.get("market") or "onbekend"
            by_market[mk] = round(by_market.get(mk, 0.0) + float(t.get("pnl_eur") or 0.0), 2)

        by_regime = {}
        for t in closed:
            rg = t.get("regime") or "ONBEKEND"
            by_regime.setdefault(rg, {"count": 0, "pnl_eur": 0.0})
            by_regime[rg]["count"] += 1
            by_regime[rg]["pnl_eur"] = round(by_regime[rg]["pnl_eur"] + float(t.get("pnl_eur") or 0.0), 2)

        sorted_coins = sorted(by_market.items(), key=lambda x: x[1])
        worst_coins = sorted_coins[:3]
        best_coins = sorted(by_market.items(), key=lambda x: x[1], reverse=True)[:3]

        filter_counts = {}
        for s in self.last_signals.values():
            if isinstance(s, dict) and s.get("reason"):
                rk = s["reason"]
                filter_counts[rk] = filter_counts.get(rk, 0) + 1
        top_filters = sorted(filter_counts.items(), key=lambda x: x[1], reverse=True)[:4]

        suggestions = list(lessons.get("lessons") or [])
        stop_stats = by_reason.get("stop") or by_reason.get("trailing_stop")
        if stop_stats and stop_stats["pnl_eur"] < 0:
            suggestions.append("Stops leverden per saldo verlies op: test ruimere ATR-stop/trailing of strengere ADX/volume-instap in de Idea Factory.")
        if sent["breadth_pct"] < 35.0:
            suggestions.append(f"Lage marktbreedte ({sent['breadth_pct']}%): focus op range-dips en vermijd achter breakouts aan rennen in zwakke markten.")
        if news.get("coin_risk"):
            suggestions.append(f"Actieve nieuws-risico's op {', '.join(news['coin_risk'])}: houd deze markten uit nieuwe instappen.")
        if worst_coins and worst_coins[0][1] < -0.15:
            suggestions.append(f"Grootste druk op munten: {', '.join(f'{m} ({v:+.2f})' for m, v in worst_coins if v < 0)}.")

        best_if = factory["top_5"][0] if factory.get("top_5") else None
        best_label = (
            f"{best_if['archetype']} (PF-OOS {best_if.get('pf_oos_pnl_pct', best_if['oos_pnl_pct']):+.2f}%, OOS {best_if['oos_pnl_pct']:+.2f}%, Recent {best_if.get('recent_pnl_pct', 0.0):+.2f}%, score {best_if['score']})"
            if best_if
            else "nog niet gedraaid"
        )
        report_dict = {
            "generated_at": now_iso(),
            "mode": self.mode,
            "active_strategy": {"version": ver, "engine": p.get("engine"), "params": p},
            "candidates": candidates,
            "archived_count": len(archived),
            "archive_lessons": lessons,
            "market_context": {
                "fng": f"{sent['fng_score']} ({sent['fng_label']})",
                "breadth_pct": sent["breadth_pct"],
                "trend_vs_range": f"{sent['trend_count']} TREND / {sent['range_count']} RANGE",
                "macro_risk_off": news.get("macro_risk_off"),
                "coin_risk": news.get("coin_risk", []),
            },
            "closed_trades_summary": {
                "sample_size": len(closed),
                "by_exit_reason": by_reason,
                "by_regime": by_regime,
                "best_coins": best_coins,
                "worst_coins": worst_coins,
            },
            "top_filter_reasons": top_filters,
            "idea_factory": {
                "total_tested": factory.get("total_tested", 0),
                "best_candidate": best_if,
                "top_5": factory.get("top_5", []),
            },
            "actionable_improvements": suggestions,
        }

        lines = [
            f"=== BOT VERBETER-LOG ({report_dict['generated_at']}) ===",
            f"Mode: {self.mode} | Actieve strategie: v{ver} ({p.get('engine')}) | Archief-versies: {len(archived)}",
            f"Markt: F&G {sent['fng_score']} ({sent['fng_label']}) | Breedte {sent['breadth_pct']}% | Regimes {sent['trend_count']}T / {sent['range_count']}R",
            f"Nieuws-risico's: {', '.join(news.get('coin_risk') or ['geen'])} | Macro risk-off: {news.get('macro_risk_off')}",
            f"Gesloten trades ({len(closed)}): per exit = {json.dumps(by_reason)} | per regime = {json.dumps(by_regime)}",
            f"Munten beste/slechtste: {json.dumps({'best': best_coins, 'worst': worst_coins})}",
            f"Top filterredenen: {json.dumps(top_filters)}",
            f"Idea Factory totaal getest: {factory.get('total_tested', 0)} | Beste: {best_label}",
            f"Archief-analyse: {json.dumps(lessons.get('avoid_ranges', {}))}",
            "Verbeterpunten voor volgende iteratie:",
        ] + [f"- {s}" for s in suggestions]

        return {
            "report": report_dict,
            "text": "\n".join(lines),
        }

    def build_morning_snapshot(self):
        """Maakt een compact ochtendrapport voor analyse (gericht op dagelijkse 06:00-check)."""
        rep = self.build_improvement_report()
        r = rep.get("report") or {}
        prices = {m: s["price"] for m, s in self.last_signals.items() if "price" in s}
        eq = round(self.equity(prices), 2)
        day_eq = self._sync_day_equity(eq)
        day_pct = round((eq - day_eq) / day_eq * 100, 2) if day_eq else 0.0
        tot_pct = round((eq / self.start_capital - 1) * 100, 2) if self.start_capital else 0.0

        with self._conn() as c:
            open_pos = [
                {
                    "market": t["market"],
                    "regime": t["regime"],
                    "entry": t["entry_price"],
                    "stop": t["stop_price"] or t["stop"],
                    "qty": t["qty"],
                }
                for t in c.execute("SELECT * FROM trades WHERE status='open'").fetchall()
            ]
            last_closed = [
                {
                    "market": t["market"],
                    "regime": t["regime"],
                    "pnl_eur": round(float(t["pnl_eur"] or 0.0), 2),
                    "reason": t["reason"],
                    "closed_at": t["closed_at"],
                }
                for t in c.execute("SELECT * FROM trades WHERE status='closed' ORDER BY id DESC LIMIT 10").fetchall()
            ]

        best_cand = (r.get("candidates") or [None])[0]
        snap = {
            "snapshot_type": "morning_0600",
            "generated_at": now_iso(),
            "mode": self.mode,
            "portfolio": {
                "equity_eur": eq,
                "cash_eur": round(self.cash(), 2),
                "day_pnl_pct": day_pct,
                "total_pnl_pct": tot_pct,
                "halted": self._get("halted") == "1",
            },
            "strategy": {
                "active_version": r.get("active_strategy", {}).get("version"),
                "best_candidate": best_cand,
                "archived_count": r.get("archived_count", 0),
                "idea_factory_tested": r.get("idea_factory", {}).get("total_tested", 0),
                "idea_factory_best": r.get("idea_factory", {}).get("best_candidate"),
            },
            "market": r.get("market_context", {}),
            "open_positions": open_pos,
            "recent_closed_trades": last_closed,
            "closed_summary": r.get("closed_trades_summary", {}),
            "archive_lessons": r.get("archive_lessons", {}),
            "actionable_improvements": r.get("actionable_improvements", []),
            "improvement_log_text": rep.get("text", ""),
            "recent_logs": self._recent_logs(15),
        }
        self._set("morning_snapshot_0600", json.dumps(snap))
        return snap

    def _maybe_morning_snapshot(self):
        """Genereert rond 06:00 Nederlandse tijd (Europe/Amsterdam) één keer per dag het ochtendrapport."""
        try:
            local_dt = datetime.now(ZoneInfo("Europe/Amsterdam"))
        except Exception:
            local_dt = datetime.now()

        day_key = local_dt.strftime("%Y-%m-%d")
        if local_dt.hour == 6 and local_dt.minute < 15:
            if self._get("last_morning_snapshot_day", "") != day_key:
                self._set("last_morning_snapshot_day", day_key)
                snap = self.build_morning_snapshot()
                self._say(
                    f"06:00 ochtendrapport klaar: equity €{snap['portfolio']['equity_eur']:.2f} "
                    f"({snap['portfolio']['day_pnl_pct']:+.2f}% vandaag)"
                )

    def get_coach_snapshot(self, refresh_if_missing=True):
        raw = self._get("morning_snapshot_0600", "")
        if raw:
            try:
                return json.loads(raw)
            except Exception:
                pass
        if refresh_if_missing:
            return self.build_morning_snapshot()
        return {}

    def switch_strategy(self, version=None, use_best_candidate=False):
        with self.lock, self._conn() as c:
            target_ver = version
            if use_best_candidate or target_ver is None:
                row = c.execute(
                    "SELECT version, score, label FROM strategies WHERE status='candidate' ORDER BY score DESC, version DESC LIMIT 1"
                ).fetchone()
                if not row:
                    raise ValueError("Geen kandidaat-strategie gevonden om naar te schakelen")
                target_ver = row["version"]
            exists = c.execute("SELECT version, status FROM strategies WHERE version=?", (int(target_ver),)).fetchone()
            if not exists:
                raise ValueError(f"Strategieversie v{target_ver} bestaat niet")
            c.execute("UPDATE strategies SET status='retired' WHERE status='active'")
            c.execute("UPDATE strategies SET status='active', approved_at=? WHERE version=?", (now_iso(), int(target_ver)))
        self._say(f"Strategie geschakeld naar v{target_ver}")
        self.notify("switch", "SYSTEM", f"Strategie -> v{target_ver}", f"Actieve strategie is nu v{target_ver}", cooldown_sec=30)
        return {"active_version": int(target_ver)}

    def ensure_v2_candidate(self):
        with self._conn() as c:
            if c.execute("SELECT 1 FROM strategies WHERE label=?", (V2_LABEL,)).fetchone():
                return None
        bt = self.backtest_params(DEFAULT_PARAMS_V2)
        with self.lock, self._conn() as c:
            if c.execute("SELECT 1 FROM strategies WHERE label=?", (V2_LABEL,)).fetchone():
                return None
            cur = c.execute(
                "INSERT INTO strategies(params,status,source,score,backtest,rationale,created_at,label) VALUES(?,?,?,?,?,?,?,?)",
                (
                    json.dumps(bt["params"]),
                    "candidate",
                    "builtin",
                    bt["score"],
                    json.dumps({"candidate": bt}),
                    "4H-trendfilter, ADX-regimes, circuitbreaker, breakeven-lock en ATR-trailing stop",
                    now_iso(),
                    V2_LABEL,
                ),
            )
        self._say(f"{V2_LABEL} kandidaat v{cur.lastrowid} opgeslagen")
        return cur.lastrowid

    def _pick_models(self, client):
        preferred = [
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
        ]
        found = []
        try:
            for m in client.models.list():
                n = (m.name or "").replace("models/", "")
                if "flash" in n and not any(x in n for x in ("image", "tts", "live", "audio", "embedding")):
                    found.append(n)
        except Exception:
            pass
        ordered = [m for m in preferred if m in found] + [m for m in found if m not in preferred]
        return ordered[:4] or preferred[:2]

    def _generate_single_ai_candidate(self, client, models, cur, seed_params, sent, news_ctx, factory_ctx, lessons, recent, focus_hint, min_score):
        prompt = (
            "You are a quantitative research agent for a multi-regime (ADX trend/range) 15-minute crypto strategy with a 4H trend filter, breakeven lock, ATR trailing stop, market sentiment and news sphere analytics. Keep engine unchanged. "
            f"Focus instruction: {focus_hint}. "
            f"Active params: {json.dumps(cur)}. Champion seed params: {json.dumps(seed_params)}. "
            f"Archive contrast lessons (avoid archive failure patterns): {json.dumps(lessons)}. "
            f"Sentiment: {json.dumps({'fng_score': sent['fng_score'], 'fng_label': sent['fng_label'], 'breadth_pct': sent['breadth_pct']})}. "
            f"News spheres study: {json.dumps(news_ctx.get('spheres', []))}. "
            f"Idea factory top: {json.dumps(factory_ctx.get('top_5', [])[:3])}. "
            f"Allowed ranges: {json.dumps({k: [v[0], v[1]] for k, v in PARAM_BOUNDS_V2.items()})}. "
            f"Recent trades: {json.dumps(recent)}. "
            'Reply with JSON only: {"params": {...all keys...}, "rationale": "korte Nederlandse uitleg"}.'
        )
        resp, used_model, last_err = None, None, None
        for model_name in models:
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                used_model = model_name
                break
            except Exception as e:
                last_err = e
        if resp is None:
            raise RuntimeError(f"Geen Gemini-model beschikbaar: {last_err}")

        raw = (resp.text or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()
        s_idx, e_idx = raw.find("{"), raw.rfind("}")
        if s_idx == -1 or e_idx == -1:
            raise ValueError(f"Geen JSON in AI-antwoord: {raw[:160]}")
        parsed = json.loads(raw[s_idx : e_idx + 1])
        bt = self.backtest_params({**parsed.get("params", {}), "engine": V2_ENGINE})
        base = self.backtest_params(cur)
        beats = float(bt["score"]) >= float(min_score)
        status_val = "candidate" if beats else "archive"
        rat = str(parsed.get("rationale", ""))[:460]
        if not beats:
            rat = f"[ARCHIEF - score {bt['score']} < drempel {float(min_score):.2f}] {rat}"
        with self.lock, self._conn() as c:
            cur_ = c.execute(
                "INSERT INTO strategies(params,status,source,score,backtest,rationale,created_at,label) VALUES(?,?,?,?,?,?,?,?)",
                (
                    json.dumps(bt["params"]),
                    status_val,
                    used_model,
                    bt["score"],
                    json.dumps({"candidate": bt, "baseline": base}),
                    rat,
                    now_iso(),
                    f"AI-{focus_hint.split(':')[0].strip()}",
                ),
            )
            version = cur_.lastrowid
        self._say(f"AI versie v{version} ({used_model}, status={status_val}, OOS {bt['out_of_sample']['net_pnl_pct']}%, score {bt['score']})")
        return {"version": version, "status": status_val, "candidate": bt, "baseline": base}

    def propose_ai_improvement(self, batch_count=None):
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            self._say("AI-voorstel fout: GEMINI_API_KEY ontbreekt")
            raise RuntimeError("GEMINI_API_KEY ontbreekt")
        try:
            from google import genai

            count = max(1, min(3, int(batch_count or self.auto_ai_batch_count)))
            with self.lock, self._conn() as c:
                _, cur = self.active_strategy()
                if not is_v2(cur):
                    cur = dict(DEFAULT_PARAMS_V2)
                _, seed_params, seed_score = self._champion_seed_locked(c)
                lessons = self._analyze_archive_lessons_locked(c)
                recent = [
                    dict(r)
                    for r in c.execute(
                        "SELECT market,pnl_eur,reason,regime,fng_score,fng_label,breadth_pct,strategy_version "
                        "FROM trades WHERE status='closed' ORDER BY id DESC LIMIT 15"
                    )
                ]
            min_score = max(float(seed_score), -0.35)
            sent = self.get_sentiment_context()
            news_ctx = self.get_news_overview()
            factory_ctx = self.get_idea_factory_state()
            client = genai.Client(api_key=key)
            models = self._pick_models(client)
            hints = [
                "Evalueer op kampioen en archief-lessen: versterk wat werkt, vermijd archief-valkuilen bij lage marktbreedte",
                "Range-dip & winstbescherming: sterkere range-dips en gecontroleerde trailing exit",
            ]
            created = []
            for idx in range(count):
                created.append(
                    self._generate_single_ai_candidate(
                        client, models, cur, seed_params, sent, news_ctx, factory_ctx, lessons, recent, hints[idx % len(hints)], min_score
                    )
                )
            first = created[0]
            return {**first, "created_versions": [x["version"] for x in created], "batch": created}
        except Exception as e:
            self._say(f"AI-voorstel fout: {e}")
            raise

    def approve(self, version):
        with self.lock, self._conn() as c:
            r = c.execute("SELECT status FROM strategies WHERE version=?", (version,)).fetchone()
            if not r:
                return False
            c.execute("UPDATE strategies SET status='retired' WHERE status='active'")
            c.execute("UPDATE strategies SET status='active',approved_at=? WHERE version=?", (now_iso(), version))
        self._say(f"Strategie v{version} goedgekeurd")
        return True

    def status(self):
        if not self._news_last_fetch:
            try:
                self.refresh_news(force=True)
            except Exception:
                pass
        prices = {m: s["price"] for m, s in self.last_signals.items() if "price" in s}
        eq = self.equity(prices)
        day_eq = self._sync_day_equity(eq)
        _, params = self.active_strategy()
        sent = self.get_sentiment_context()
        eff_rsi_exit = min(90.0, max(65.0, float(params.get("rsi_exit", 75.0)) + sent.get("rsi_exit_shift", 0.0)))
        open_trades_raw = self.open_trades()
        open_markets_now = [t["market"] for t in open_trades_raw]
        with self.lock:
            self._prune_stale_alerts_locked(open_markets_now)

        open_list = []
        for t in open_trades_raw:
            sig = self.last_signals.get(t["market"]) or {}
            cur_px = float(sig.get("price") or t["entry_price"])
            stop_px = float(t.get("stop_price") or t.get("stop") or 0.0)
            pnl_eur = cur_px * (1.0 - FEE) * float(t["qty"]) - float(t["entry_price"]) * (1.0 + FEE) * float(t["qty"])
            sell_reasons = []
            if stop_px > 0 and cur_px <= stop_px * 1.004:
                sell_reasons.append(f"dicht bij/onder stop (€{stop_px:.4f})")
            if (sig.get("rsi") or 0) >= eff_rsi_exit:
                sell_reasons.append(f"RSI {sig.get('rsi')} >= {eff_rsi_exit:.1f}")
            if t.get("regime") == "RANGE" and sig.get("bbm") and cur_px >= float(sig["bbm"]) and cur_px >= float(t["entry_price"]) * (1 + float(params.get("be_lock_pct", 0.6)) / 100):
                sell_reasons.append("Bollinger-midden met winstlock")
            t["sell_now"] = bool(sell_reasons)
            t["sell_reason"] = " · ".join(sell_reasons)
            if t["sell_now"]:
                self.notify(
                    "sell_now",
                    t["market"],
                    f"VERKOOP NU: {t['market']}",
                    f"{t['market']} @ €{cur_px:.4f} (P&L €{pnl_eur:+.2f}) — {t['sell_reason']}",
                    cooldown_sec=900,
                )
            else:
                with self.lock:
                    self.alerts = [
                        a for a in self.alerts
                        if not (a.get("kind") == "sell_now" and a.get("market") == t["market"])
                    ]
            open_list.append(t)

        with self._conn() as c:
            closed = [dict(r) for r in c.execute("SELECT * FROM trades WHERE status='closed' ORDER BY id DESC LIMIT 20")]
            strategies = [
                dict(r)
                for r in c.execute(
                    "SELECT * FROM strategies WHERE status IN ('active','candidate','retired') "
                    "ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'candidate' THEN 1 ELSE 2 END, version DESC LIMIT 12"
                ).fetchall()
            ]
        total_pnl = sum(t["pnl_eur"] or 0 for t in closed)
        version = self.active_strategy()[0]
        for s in strategies:
            s["params"] = json.loads(s["params"])
            s["backtest"] = json.loads(s["backtest"]) if s["backtest"] else None
        return {
            "mode": self.mode,
            "equity": round(eq, 2),
            "cash": round(self.cash(), 2),
            "start_capital": self.start_capital,
            "pnl_total_pct": round((eq / self.start_capital - 1) * 100, 2),
            "pnl_today_pct": round((eq - day_eq) / day_eq * 100, 2) if day_eq else 0.0,
            "halted": self._get("halted") == "1",
            "max_daily_loss_pct": self.max_daily_loss,
            "open_trades": open_list,
            "closed_trades": closed,
            "closed_pnl_eur": round(total_pnl, 2),
            "signals": self.last_signals,
            "sentiment": sent,
            "news": self.get_news_overview(),
            "idea_factory": self.get_idea_factory_state(),
            "improvement_report": self.build_improvement_report(),
            "morning_snapshot": self.get_coach_snapshot(refresh_if_missing=False),
            "alerts": list(self.alerts[:12]),
            "push_enabled": bool(self.ntfy_topic),
            "ntfy_topic": self.ntfy_topic,
            "last_scan": self.last_scan,
            "is_scanning": self.is_scanning,
            "scan_progress": self.scan_progress,
            "active_version": version,
            "active_params": params,
            "strategies": strategies,
            "tournament": self.get_tournament_standings(),
            "markets": self.scan_markets(),
            "excluded": sorted(self.excluded),
            "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
            "log": self._recent_logs(),
            "scan_log": getattr(self, "scan_log", []),
            "engine": V2_ENGINE if is_v2(params) else "legacy",
        }
