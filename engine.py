"""Bitvavo self-improving trading engine (paper by default) with 2-sided sentiment & daily arena."""
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError
import json
import os
import sqlite3
import threading
import time
import urllib.error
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
FNG_API = "https://api.alternative.me/fng/?limit=2"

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

TOURNAMENT_BOTS = {
    "trend_rider": {
        "name": "Trend Rider",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_trend": 23.0,
            "rsi_trend_min": 38.0,
            "rsi_trend_max": 66.0,
            "vol_mult_trend": 1.15,
            "atr_trail": 1.9,
            "rsi_exit": 78.0,
        },
    },
    "range_sniper": {
        "name": "Range Sniper",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_range": 22.0,
            "rsi_range_max": 35.0,
            "vol_mult_range": 1.05,
            "atr_stop": 1.5,
            "be_trigger_pct": 1.0,
            "be_lock_pct": 0.6,
        },
    },
    "safe_shield": {
        "name": "Strakke Stop",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_trend": 27.0,
            "vol_mult_trend": 1.4,
            "atr_stop": 1.3,
            "atr_trail": 1.3,
            "be_trigger_pct": 1.0,
            "be_lock_pct": 0.6,
            "rsi_exit": 72.0,
        },
    },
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
                out
