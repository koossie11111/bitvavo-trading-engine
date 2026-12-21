"""Bitvavo trading engine v3.

Multi-regime strategie, RSS-invloedssferen, 5-bot toernooi, Idea Factory en AI-voorstellen,
nu met: validatiepoort (hold-out, walk-forward folds, kostenstress, parameter-buren, bootstrap & CVaR-95%),
snelle numpy-portefeuillesimulatie met breadth-filter, champion/challenger-beveiliging bij
strategiewissels, volatiliteits- & beta-risicobeheer, afwijkingsmonitor en atomaire SQLite-administratie.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import threading
import time
import traceback
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import logging
import sys
import urllib.parse
from decimal import Decimal, ROUND_DOWN

try:
    from defusedxml import ElementTree as SafeET
    _HAS_DEFUSEDXML = True
except ImportError:
    SafeET = None
    _HAS_DEFUSEDXML = False

try:
    import evolution  # Evolution Lab (evolution.py naast app.py)
except ImportError:
    evolution = None

import signal_modules as sigmod  # extra instapmodules (signal_modules.py naast app.py)

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_a, **_kw):
        return False
import numpy as np
import pandas as pd

load_dotenv()

try:
    from catalyst_layer import (
        MAX_OPEN_TRADES as CATALYST_MAX_TRADES,
        CatalystScanner,
        FunnelTracker,
        can_open_trade as catalyst_can_open_trade,
        classify_opportunity as catalyst_classify_opportunity,
    )
    _HAS_CATALYST = True
except Exception as _cat_err:
    CATALYST_MAX_TRADES = 15
    CatalystScanner = None
    FunnelTracker = None
    catalyst_can_open_trade = None
    catalyst_classify_opportunity = None
    _HAS_CATALYST = False

try:
    from friday_quant_suite import (
        DEFAULT_EXCLUDED_COINS,
        QuantStrategySuite,
        build_psychology_checklist,
        build_trading_plan,
        compute_calibrated_stop,
        compute_zscore,
        evaluate_strategy_gate,
        generate_mistake_review,
        is_coin_cooled_down,
        passes_mean_reversion_filter,
        run_stress_test,
        should_trigger_hard_stop,
    )
    _HAS_QUANT_SUITE = True
except Exception as _quant_err:
    _HAS_QUANT_SUITE = False
try:
    from bitvavo_execution_bridge import evaluate_execution, sync_engine_cash_eur
    _HAS_EXEC_BRIDGE = True
except Exception as _bridge_err:
    evaluate_execution = None
    sync_engine_cash_eur = None
    _HAS_EXEC_BRIDGE = False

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
FEE = float(os.getenv("FEE_PCT", "0.25")) / 100.0
STABLE_BASES = {
    "USDC", "USDT", "EUROP", "EURC", "EURCV", "EURI", "EURE", "EURQ", "EURS", "EURT", "DAI", "PYUSD",
    "FDUSD", "TUSD", "USDE", "USDS", "USD1", "RLUSD", "USDP", "USDQ", "BUSD", "GUSD", "FRAX", "LUSD", "USDD",
}


def is_stablecoin(market):
    return str(market).upper().split("-")[0] in STABLE_BASES


class BitvavoRateGuard:
    """Houdt het Bitvavo-gewichtslimiet (1000/min per IP) bij en pauzeert alle calls tijdens een ban."""

    def __init__(self, low_water=150):
        self.lock = threading.Lock()
        self.low_water = low_water
        self.remaining = None
        self.reset_at = 0.0
        self.ban_until = 0.0
        self.bans = 0

    def pause_left(self, essential=False):
        now = time.time()
        with self.lock:
            if now < self.ban_until:
                return self.ban_until - now
            if self.remaining is not None and now < self.reset_at:
                floor = 15 if essential else self.low_water
                if self.remaining < floor:
                    return self.reset_at - now
        return 0.0

    def check(self, essential=False):
        left = self.pause_left(essential)
        if left > 0:
            raise RuntimeError(f"Bitvavo rate-limit pauze ({left:.0f}s)")

    def update(self, headers):
        try:
            rem = headers.get("bitvavo-ratelimit-remaining")
            rst = headers.get("bitvavo-ratelimit-resetat")
            with self.lock:
                if rem is not None:
                    self.remaining = int(rem)
                if rst:
                    self.reset_at = int(rst) / 1000.0
        except (TypeError, ValueError):
            pass

    def on_limit_error(self, body=""):
        m = re.search(r"(\d{13})", body or "")
        now = time.time()
        with self.lock:
            self.bans += 1
            until = int(m.group(1)) / 1000.0 if m else now + min(300, 60 * self.bans)
            self.ban_until = max(self.ban_until, until, now + 5)
            return self.ban_until - now

    def state(self):
        left = self.pause_left()
        with self.lock:
            return {
                "paused": left > 0,
                "pause_left_sec": round(left),
                "weight_remaining": self.remaining,
                "bans": self.bans,
            }


def _csv(name, default):
    return [m.strip().upper() for m in os.getenv(name, default).split(",") if m.strip()]


def _bool(name, default):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def _fin(x, default=0.0):
    """Maak een getal JSON- en rekenveilig (geen NaN/inf)."""
    if isinstance(x, pd.Series):
        if x.empty:
            return default
        x = x.iloc[-1]
    elif isinstance(x, np.ndarray):
        if x.size == 0:
            return default
        x = x.flat[-1]
    try:
        x = float(x)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


# ---------------------------------------------------------------- logging van genegeerde fouten (punt 5)
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
_LOG = logging.getLogger("trading_engine")
SWALLOWED = {}
_SWALLOW_LAST = {}
_SWALLOW_LOCK = threading.Lock()


def log_swallowed(where, exc=None):
    """Telt een bewust genegeerde fout en logt hem maximaal 1x per minuut per plek (nooit stil)."""
    now = time.time()
    with _SWALLOW_LOCK:
        SWALLOWED[where] = SWALLOWED.get(where, 0) + 1
        n = SWALLOWED[where]
        emit = (now - _SWALLOW_LAST.get(where, 0.0)) >= 60.0
        if emit:
            _SWALLOW_LAST[where] = now
    if emit:
        _LOG.warning(
            "genegeerde fout in %s (totaal %d): %s: %s",
            where, n, type(exc).__name__ if exc is not None else "-", exc,
        )


# ---------------------------------------------------------------- veilige HTTP / XML (punt 6)
ALLOW_INSECURE_HTTP = _bool("ALLOW_INSECURE_HTTP", "0")
MAX_FEED_BYTES = 2_000_000


def require_https(url, what="url"):
    """Staat alleen https toe (http alleen met ALLOW_INSECURE_HTTP=1); weigert file:, ftp: en dergelijke."""
    u = str(url or "").strip()
    parsed = urllib.parse.urlparse(u)
    if parsed.netloc and (parsed.scheme == "https" or (parsed.scheme == "http" and ALLOW_INSECURE_HTTP)):
        return u
    raise ValueError(f"{what} geweigerd: alleen https is toegestaan (schema: {parsed.scheme or 'geen'})")


def parse_feed_xml(xml_bytes):
    """Parseert RSS/Atom veilig: defusedxml indien aanwezig, anders weigeren we DTD/entity-declaraties."""
    if _HAS_DEFUSEDXML:
        return SafeET.fromstring(xml_bytes)
    low = xml_bytes.lower()
    if b"<!doctype" in low or b"<!entity" in low:
        raise ValueError("XML met DTD/entity geweigerd (installeer defusedxml voor volledige bescherming)")
    return ET.fromstring(xml_bytes)


RATE_GUARD = BitvavoRateGuard(low_water=int(os.getenv("RATE_LIMIT_LOW_WATER", "150")))
SLIP = float(os.getenv("SLIPPAGE_PCT", "0.05")) / 100.0
MAX_HOLD_HOURS = float(os.getenv("MAX_HOLD_HOURS", "18.0"))
MAX_SPREAD_PCT = float(os.getenv("MAX_SPREAD_PCT", "1.20"))
MIN_TICK_PRICE_EUR = float(os.getenv("MIN_TICK_PRICE_EUR", "0.00005"))
WATCH_RISK_COINS = set(_csv("WATCH_RISK_COINS", "COW-EUR,TAI-EUR,1INCH-EUR,LISTA-EUR"))

NEWS_FEEDS = [
    {"source": "CoinDesk", "url": "https://www.coindesk.com/arc/outboundfeeds/rss/", "default_sphere": "Regelgeving & ETF"},
    {"source": "Cointelegraph", "url": "https://cointelegraph.com/rss", "default_sphere": "Adoptie & Sentiment"},
    {"source": "Decrypt", "url": "https://decrypt.co/feed", "default_sphere": "Protocol & Exploits"},
    {"source": "CryptoSlate", "url": "https://cryptoslate.com/feed/", "default_sphere": "Macro & Rente"},
    {"source": "TheBlock", "url": "https://www.theblock.co/rss.xml", "default_sphere": "Regelgeving & ETF"},
    {"source": "WuBlockchain", "url": "https://wublock.substack.com/feed", "default_sphere": "Adoptie & Sentiment"},
    {"source": "BitcoinMagazine", "url": "https://bitcoinmagazine.com/.rss/full/", "default_sphere": "Adoptie & Sentiment"},
    {
        "source": "AsiaGlobalMacro",
        "url": "https://news.google.com/rss/search?q=(crypto+OR+bitcoin+OR+ethereum+OR+%22Olivier+Janssens%22+OR+%22network+state%22)+(Asia+OR+Hong+Kong+OR+Singapore+OR+Nevis+OR+ETF)&hl=en-US&gl=US&ceid=US:en",
        "default_sphere": "Adoptie & Sentiment",
    },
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
        "hong kong", "singapore", "asia", "boj", "pboc", "liquidity",
    ],
    "Regelgeving & ETF": [
        "sec", "etf", "mica", "regulation", "lawsuit", "court", "approval", "approved",
        "gensler", "blackrock", "fidelity", "institutional", "license", "compliance", "ban",
        "special economic zone", "special sustainability zone", "network state", "nevis",
    ],
    "Protocol & Exploits": [
        "hack", "exploit", "vulnerability", "outage", "halt", "upgrade", "mainnet",
        "fork", "bridge", "drained", "breach", "security", "bug", "validator",
    ],
    "Adoptie & Sentiment": [
        "listing", "listed", "partnership", "adoption", "whale", "surge", "rally",
        "plunge", "crash", "launch", "airdrop", "treasury reserve", "accumulat",
        "olivier janssens", "destiny", "strategic bitcoin reserve", "buyback", "korea", "japan",
    ],
}

POSITIVE_WORDS = {
    "approve", "approved", "approval", "surge", "rally", "bullish", "inflow", "inflows",
    "adoption", "partnership", "launch", "upgrade", "record", "gain", "soar", "breakout",
    "accumulat", "institutional", "listing", "listed", "greenlight", "boost", "buyback",
    "reserve", "goedkeuring", "doorbraak", "adoptie",
}

NEGATIVE_WORDS = {
    "hack", "hacked", "exploit", "drained", "ban", "banned", "lawsuit", "sue", "sued",
    "crash", "plunge", "bearish", "outflow", "outflows", "halt", "outage", "breach",
    "fraud", "insolvency", "bankrupt", "fine", "crackdown", "tariff", "recession", "liquidation",
    "verbod", "rechtszaak", "faillissement",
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
    "APTOS": "APT",
    "ARBITRUM": "ARB",
    "SUI": "SUI",
    "TONCOIN": "TON",
}

STEM_PREFIXES = ("accumulat",)

DEFAULT_PARAMS_V2 = {
    "engine": V2_ENGINE,
    "adx_trend": 23.0,
    "adx_range": 22.0,
    "rsi_trend_min": 38.0,
    "rsi_trend_max": 66.0,
    "vol_mult_trend": 1.05,
    "rsi_range_max": 36.0,
    "vol_mult_range": 0.95,
    "atr_stop": 2.75,
    "atr_trail": 2.35,
    "be_trigger_pct": 1.35,
    "be_lock_pct": 0.75,
    "rsi_exit": 78.0,
    "max_hold_bars": 72,
}
DEFAULT_PARAMS_V2.update(sigmod.MODULE_DEFAULTS)

IDEA_ARCHETYPES = {
    "trend_momentum": {
        "label": "Trend Momentum",
        "overrides": {"adx_trend": 22.0, "rsi_trend_min": 37.0, "rsi_trend_max": 67.0, "vol_mult_trend": 1.05, "atr_stop": 2.3, "atr_trail": 2.1, "be_trigger_pct": 1.35, "rsi_exit": 78.0},
    },
    "dip_mean_reversion": {
        "label": "Dip Mean-Reversion",
        "overrides": {"adx_range": 24.0, "rsi_range_max": 39.0, "vol_mult_range": 0.9, "atr_stop": 2.2, "atr_trail": 1.9, "be_trigger_pct": 1.2, "be_lock_pct": 0.65, "rsi_exit": 75.0},
    },
    "tight_risk_lock": {
        "label": "Strakke Risico-Lock",
        "overrides": {"adx_trend": 25.0, "vol_mult_trend": 1.2, "atr_stop": 2.0, "atr_trail": 1.75, "be_trigger_pct": 1.15, "be_lock_pct": 0.65, "rsi_exit": 74.0},
    },
    "wide_swing_runner": {
        "label": "Ruime Swing-Runner",
        "overrides": {"adx_trend": 22.0, "rsi_trend_min": 36.0, "rsi_trend_max": 68.0, "vol_mult_trend": 1.05, "atr_stop": 2.8, "atr_trail": 2.5, "be_trigger_pct": 1.6, "rsi_exit": 80.0},
    },
    "breakout_guard": {
        "label": "Breakout-Wachter",
        "overrides": {"adx_trend": 26.0, "adx_range": 23.0, "rsi_range_max": 37.0, "vol_mult_trend": 1.25, "atr_stop": 2.4, "atr_trail": 2.0, "be_trigger_pct": 1.35, "rsi_exit": 76.0},
    },
    "bollinger_mean_reversion": {
        "label": "Bollinger Mean-Reversion",
        "overrides": {"adx_range": 25.0, "rsi_range_max": 37.0, "vol_mult_range": 0.95, "atr_stop": 2.85, "atr_trail": 2.2, "be_trigger_pct": 1.15, "be_lock_pct": 0.75, "rsi_exit": 76.0},
    },
    "asia_volume_breakout": {
        "label": "Asia/Volume Breakout",
        "overrides": {"adx_trend": 26.5, "rsi_trend_min": 42.0, "rsi_trend_max": 66.0, "vol_mult_trend": 1.35, "atr_stop": 2.5, "atr_trail": 2.15, "be_trigger_pct": 1.35, "be_lock_pct": 0.75, "rsi_exit": 78.0},
    },
    "volatility_combo_swing": {
        "label": "Volatility COMBO Swing",
        "overrides": {"adx_trend": 23.5, "adx_range": 23.5, "rsi_range_max": 38.0, "vol_mult_trend": 1.15, "atr_stop": 2.85, "atr_trail": 2.45, "be_trigger_pct": 1.45, "be_lock_pct": 0.80, "rsi_exit": 79.0},
    },
    "range_bb_mid_exit": {
        "label": "Range BB-Mid Exit",
        "overrides": {"adx_range": 24.0, "rsi_range_max": 37.0, "vol_mult_range": 1.0, "atr_stop": 2.6, "atr_trail": 2.0, "be_trigger_pct": 1.0, "be_lock_pct": 0.75, "rsi_exit": 77.0},
    },
    "donchian_breakout_filtered": {
        "label": "Donchian Breakout Filtered",
        "overrides": {"adx_trend": 27.0, "rsi_trend_min": 44.0, "rsi_trend_max": 68.0, "vol_mult_trend": 1.4, "atr_stop": 2.6, "atr_trail": 2.2, "be_trigger_pct": 1.4, "be_lock_pct": 0.75, "rsi_exit": 80.0},
    },
    "momentum_trend_only": {
        "label": "Momentum Trend Only",
        "overrides": {"adx_trend": 25.0, "adx_range": 18.0, "rsi_trend_min": 42.0, "rsi_trend_max": 67.0, "vol_mult_trend": 1.25, "atr_stop": 2.5, "atr_trail": 2.2, "be_trigger_pct": 1.35, "be_lock_pct": 0.75, "rsi_exit": 79.0},
    },
    "volatility_squeeze_expansion": {
        "label": "Volatility Squeeze Expansion",
        "overrides": {"adx_trend": 24.0, "rsi_trend_min": 40.0, "rsi_trend_max": 68.0, "vol_mult_trend": 1.3, "atr_stop": 2.4, "atr_trail": 2.05, "be_trigger_pct": 1.2, "be_lock_pct": 0.75, "rsi_exit": 78.0},
    },
}

TOURNAMENT_BOTS = {
    "trend_rider": {
        "name": "Trend Rider",
        "kind": "tech",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_trend": 22.0,
            "rsi_trend_min": 37.0,
            "rsi_trend_max": 67.0,
            "vol_mult_trend": 1.05,
            "atr_stop": 2.4,
            "atr_trail": 2.15,
            "be_trigger_pct": 1.4,
            "rsi_exit": 78.0,
        },
    },
    "range_sniper": {
        "name": "Range Sniper",
        "kind": "tech",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_range": 23.0,
            "rsi_range_max": 38.0,
            "vol_mult_range": 0.95,
            "atr_stop": 2.2,
            "atr_trail": 1.9,
            "be_trigger_pct": 1.25,
        },
    },
    "bollinger_rebound": {
        "name": "Bollinger Rebound",
        "kind": "tech",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_range": 25.0,
            "rsi_range_max": 37.0,
            "vol_mult_range": 0.95,
            "atr_stop": 2.85,
            "atr_trail": 2.2,
            "be_trigger_pct": 1.15,
            "be_lock_pct": 0.75,
            "rsi_exit": 76.0,
        },
    },
    "breakout_guard": {
        "name": "Breakout Guard",
        "kind": "tech",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_trend": 26.0,
            "adx_range": 23.0,
            "rsi_range_max": 37.0,
            "vol_mult_trend": 1.25,
            "atr_stop": 2.4,
            "atr_trail": 2.0,
            "be_trigger_pct": 1.35,
            "rsi_exit": 76.0,
        },
    },
    "tight_risk_lock": {
        "name": "Tight Risk-Lock",
        "kind": "tech",
        "params": {
            **DEFAULT_PARAMS_V2,
            "adx_trend": 25.0,
            "vol_mult_trend": 1.2,
            "atr_stop": 2.25,
            "atr_trail": 2.25,
            "be_trigger_pct": 1.15,
            "be_lock_pct": 0.75,
            "rsi_exit": 74.0,
        },
    },

}


def add_v2_indicators(df):
    df = df.copy()
    df["ema20"] = ema(df["close"], 20)
    df["ema50"] = ema(df["close"], 50)
    df["rsi"] = rsi(df["close"], 14)
    df["rsi_fast"] = rsi(df["close"], 2)
    rng_hl = (df["high"] - df["low"]).replace(0, np.nan)
    df["ibs"] = ((df["close"] - df["low"]) / rng_hl).clip(0.0, 1.0).fillna(0.5)
    rsi_min20 = df["rsi"].rolling(20).min()
    rsi_max20 = df["rsi"].rolling(20).max()
    rsi_span = (rsi_max20 - rsi_min20).replace(0, np.nan)
    df["rsi_norm"] = ((df["rsi"] - rsi_min20) / rsi_span).clip(0.0, 1.0).fillna(0.5)
    df["prev_high"] = df["high"].shift(1)
    df["atr"] = atr(df, 14)
    df["atr_pct"] = df["atr"] / df["close"] * 100
    df["atr_avg"] = df["atr_pct"].rolling(20).mean()
    # Kwantitatieve log-return volatiliteit (sigma over 20 bars, in %)
    log_ret = np.log((df["close"] / df["close"].shift(1)).replace(0, np.nan))
    df["sigma_pct"] = log_ret.rolling(20).std(ddof=1) * 100.0
    df["vol_spike"] = (df["atr_pct"] > 1.6 * df["atr_avg"]) & (df["close"] > df["open"])
    df["bbm"] = df["close"].rolling(20).mean()
    sd = df["close"].rolling(20).std(ddof=0)
    df["bbu"], df["bbl"] = df["bbm"] + 2 * sd, df["bbm"] - 2 * sd
    df["vsma"] = df["volume"].rolling(20).mean()
    df["adx"] = adx(df, 14)
    rolling_z = (df["close"] - df["bbm"]) / sd.replace(0, np.nan)
    computed_z = None
    if _HAS_QUANT_SUITE:
        try:
            res_z = compute_zscore(df["close"], 20)
            if isinstance(res_z, pd.Series) and len(res_z) == len(df):
                computed_z = res_z
            elif isinstance(res_z, (np.ndarray, list)) and len(res_z) == len(df):
                computed_z = pd.Series(res_z, index=df.index)
        except Exception:
            computed_z = None
    df["zscore"] = computed_z if computed_z is not None else rolling_z
    return sigmod.add_module_columns(df)


PARAM_BOUNDS_V2 = {
    "adx_trend": (18.0, 38.0, float),
    "adx_range": (12.0, 28.0, float),
    "rsi_trend_min": (30.0, 55.0, float),
    "rsi_trend_max": (55.0, 76.0, float),
    "vol_mult_trend": (0.8, 2.8, float),
    "rsi_range_max": (18.0, 44.0, float),
    "vol_mult_range": (0.7, 2.6, float),
    "atr_stop": (2.25, 4.5, float),
    "atr_trail": (2.25, 4.2, float),
    "be_trigger_pct": (0.9, 3.2, float),
    "be_lock_pct": (0.75, 1.2, float),
    "rsi_exit": (66.0, 90.0, float),
    "max_hold_bars": (24, 144, int),
}
PARAM_BOUNDS_V2.update(sigmod.MODULE_BOUNDS)

DEFAULT_PARAMS = {
    "ema_fast": 12,
    "ema_slow": 26,
    "rsi_period": 14,
    "rsi_min": 45.0,
    "rsi_max": 70.0,
    "atr_period": 14,
    "atr_stop": 2.5,
    "atr_take": 3.8,
}

PARAM_BOUNDS = {
    "ema_fast": (3, 50, int),
    "ema_slow": (10, 200, int),
    "rsi_period": (5, 30, int),
    "rsi_min": (20.0, 60.0, float),
    "rsi_max": (55.0, 90.0, float),
    "atr_period": (5, 30, int),
    "atr_stop": (0.8, 5.5, float),
    "atr_take": (0.8, 10.0, float),
}


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def today_str():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    out = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    out = out.where(~((dn == 0) & (up > 0)), 100.0)
    out = out.where(~((dn == 0) & (up == 0) & d.notna()), 50.0)
    return out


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
                    v = min(max(float(raw[k]), lo), hi)
                    out[k] = int(round(v)) if (typ is int and k in sigmod.MODULE_BOUNDS) else typ(v)
                except (TypeError, ValueError):
                    pass
        if out["rsi_trend_min"] >= out["rsi_trend_max"]:
            out["rsi_trend_max"] = min(76.0, out["rsi_trend_min"] + 15.0)
        sigmod.repair_module_genes(out)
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


def compute_cvar(pnls, alpha=0.05):
    """Conditional Value at Risk (Expected Shortfall): gemiddelde PnL in de slechtste alpha-staart."""
    arr = np.asarray([float(x) for x in (pnls or []) if math.isfinite(float(x))], dtype=float)
    if arr.size == 0:
        return None
    q = float(np.quantile(arr, alpha))
    tail = arr[arr <= q]
    if tail.size == 0:
        return round(q, 4)
    return round(float(tail.mean()), 4)


# ---------------------------------------------------------------- nieuws-classificatie
def _token_variants(tok):
    v = {tok}
    if tok.endswith("ing") and len(tok) > 5:
        v.add(tok[:-3])
    if tok.endswith("ed") and len(tok) > 4:
        v.add(tok[:-2])
        v.add(tok[:-1])
    if tok.endswith("es") and len(tok) > 4:
        v.add(tok[:-2])
    if tok.endswith("s") and len(tok) > 3:
        v.add(tok[:-1])
    return v


def keyword_hits(keywords, low, tokens):
    expanded = set()
    for t in tokens:
        expanded |= _token_variants(t)
    hits = 0
    for kw in keywords:
        if " " in kw:
            if kw in low:
                hits += 1
        elif kw in STEM_PREFIXES:
            if any(t.startswith(kw) for t in tokens):
                hits += 1
        elif kw in expanded:
            hits += 1
    return hits


# ---------------------------------------------------------------- regime-classificatie
def _thresholds(p, breadth_pct=None):
    trend_adx_req = float(p["adx_trend"])
    trend_vol_mult = float(p["vol_mult_trend"])
    range_adx_req = float(p["adx_range"])
    range_rsi_max = float(p["rsi_range_max"])

    if breadth_pct is not None and breadth_pct > 0:
        if breadth_pct < 20.0:
            trend_adx_req += 3.5
            trend_vol_mult = round(trend_vol_mult * 1.25, 2)
            range_adx_req = min(28.0, range_adx_req + 3.0)
            range_rsi_max = min(44.0, range_rsi_max + 3.5)
        elif breadth_pct < 30.0:
            trend_adx_req += 2.5
            trend_vol_mult = round(trend_vol_mult * 1.15, 2)
            range_adx_req = min(27.0, range_adx_req + 2.5)
            range_rsi_max = min(44.0, range_rsi_max + 2.5)
        elif breadth_pct < 38.0:
            trend_adx_req += 1.5
            trend_vol_mult = round(trend_vol_mult * 1.1, 2)
            range_adx_req = min(26.0, range_adx_req + 1.5)
            range_rsi_max = min(44.0, range_rsi_max + 2.0)
        elif breadth_pct >= 60.0:
            trend_adx_req = max(18.0, trend_adx_req - 1.5)
            trend_vol_mult = round(max(0.75, trend_vol_mult * 0.92), 2)
    return trend_adx_req, trend_vol_mult, range_adx_req, range_rsi_max


def classify(adx_v, uptrend, breaker, close, ema20, rsi_v, vol, vsma, bbl, p, breadth_pct=None, mom_pct=None, price_above_ema20=None, fng_score=None, live_price=None):
    if breaker:
        return "PAUSE", f"Breaker: {breaker}", False

    trend_adx_req, trend_vol_mult, range_adx_req, range_rsi_max = _thresholds(p, breadth_pct)
    fearful = fng_score is not None and int(fng_score) <= 25
    if fearful:
        trend_adx_req += 3.0
        trend_vol_mult = round(trend_vol_mult * 1.15, 2)
        range_rsi_max = min(range_rsi_max, 32.0)

    has_vol = bool(vsma and vol >= max(1.1, trend_vol_mult) * vsma)
    live_up = bool(price_above_ema20) if price_above_ema20 is not None else (close > ema20)
    strong_mom = mom_pct is not None and mom_pct >= 3.5 and live_up and has_vol and adx_v >= max(17.0, trend_adx_req - 4.0)

    if strong_mom and rsi_v <= 84.0:
        return "TREND", f"Sterk actueel momentum ({mom_pct:+.1f}%)", True

    # Smart Rebound setup: oversold confirmation right at/below lower Bollinger + volume surge
    px_now = float(live_price) if (live_price is not None and live_price > 0) else float(close)
    weak_mkt = breadth_pct is not None and float(breadth_pct) < 35.0
    bouncing = px_now > close and close <= (bbl * (1.001 if weak_mkt else 1.004))
    rebound_rsi_cap = 36.5 if fearful else 35.0
    rebound_vol_mult = max(1.20 if weak_mkt else 1.05, p["vol_mult_range"])
    if bouncing and rsi_v <= rebound_rsi_cap and bool(vsma and vol >= rebound_vol_mult * vsma):
        return "REBOUND", f"Oversold veerkracht bij onder-Bollinger (RSI {rsi_v:.1f})", True

    if not uptrend:
        return "PAUSE", "15m/1H geen uptrend", False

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
        if not (close <= bbl * 1.004):
            reasons.append("koers boven onder-Bollinger")
        if not (rsi_v <= range_rsi_max):
            reasons.append(f"RSI {rsi_v:.1f} > {range_rsi_max:.0f}")
        if not (vsma and vol >= p["vol_mult_range"] * vsma):
            reasons.append("volume te laag voor dip")
        ok = len(reasons) == 0
        return "RANGE", ("Klaar voor range-dip" if ok else ", ".join(reasons)), bool(ok)
    return "PAUSE", f"ADX {adx_v:.1f} tussen range ({range_adx_req:.0f}) en trend ({trend_adx_req:.0f})", False


def classify_fast(adx_v, uptrend, breaker, close, ema20, rsi_v, vol, vsma, bbl, p, breadth_pct=None):
    if breaker or not uptrend:
        return "PAUSE", False
    t_adx, t_vol, r_adx, r_rsi = _thresholds(p, breadth_pct)
    if adx_v >= t_adx:
        ok = (close > ema20 and p["rsi_trend_min"] <= rsi_v <= p["rsi_trend_max"]
              and bool(vsma) and vol >= t_vol * vsma)
        return "TREND", bool(ok)
    if adx_v < r_adx:
        ok = close <= bbl and rsi_v <= r_rsi and bool(vsma) and vol >= p["vol_mult_range"] * vsma
        return "RANGE", bool(ok)
    return "PAUSE", False


def _regime_run_info(d15, p, breadth_pct=None):
    """Bepaalt regime-duur (aantal opeenvolgende 15m-bars) en recente regime-overgang."""
    if d15 is None or len(d15) < 4:
        return 1, "STABLE"
    t_adx, _, r_adx, _ = _thresholds(p, breadth_pct)
    tail = d15.iloc[-33:-1] if len(d15) >= 33 else d15.iloc[:-1]
    labels = []
    for row in tail.itertuples():
        adx_i = _fin(getattr(row, "adx", None), 0.0)
        c_i = _fin(getattr(row, "close", None), 0.0)
        e50_i = _fin(getattr(row, "ema50", None), c_i)
        if c_i <= e50_i:
            labels.append("PAUSE")
        elif adx_i >= t_adx:
            labels.append("TREND")
        elif adx_i < r_adx:
            labels.append("RANGE")
        else:
            labels.append("PAUSE")
    if not labels:
        return 1, "STABLE"
    cur = labels[-1]
    bars = 1
    prev_reg = None
    for lb in reversed(labels[:-1]):
        if lb == cur:
            bars += 1
        else:
            prev_reg = lb
            break
    transition = f"{prev_reg}->{cur}" if (prev_reg and bars <= 3) else f"{cur} ({bars}b)"
    return bars, transition


def estimate_setup_probability(regime, adx_v, rsi_v, rsi_norm_v, ibs_v, vol_ratio_v,
                               uptrend, breadth_pct=None, fng_score=None, regime_bars=1):
    """Lichte, deterministische kansinschatting (0-100%) op een winstgevende opvolging."""
    score = 50.0
    if uptrend:
        score += 6.0
    else:
        score -= 8.0

    if regime == "TREND":
        score += min(10.0, max(-4.0, (adx_v - 22.0) * 0.65))
        if 42.0 <= rsi_v <= 64.0:
            score += 5.0
        elif rsi_v > 72.0:
            score -= 6.0
        if 2 <= regime_bars <= 10:
            score += 4.0
        elif regime_bars > 18:
            score -= 4.0
    elif regime in ("RANGE", "REBOUND", "BOLLINGER_DIP"):
        if rsi_v <= 34.0:
            score += 7.0
        if rsi_norm_v <= 0.25:
            score += 5.0
        if ibs_v <= 0.35:
            score += 4.0
        if regime_bars >= 16:
            score -= 4.5

    if vol_ratio_v >= 1.5:
        score += 6.0
    elif vol_ratio_v >= 1.1:
        score += 2.5
    elif vol_ratio_v < 0.85:
        score -= 5.0

    if breadth_pct is not None:
        if breadth_pct >= 55.0:
            score += 4.5
        elif breadth_pct < 25.0:
            score -= 5.5

    if fng_score is not None:
        fg = int(fng_score)
        if fg <= 12 and regime in ("RANGE", "REBOUND", "BOLLINGER_DIP"):
            score -= 2.0
        elif fg <= 22 and regime in ("RANGE", "REBOUND", "BOLLINGER_DIP") and rsi_v <= 32.0:
            score += 1.5
        elif fg >= 80:
            score -= 4.5


    return round(max(15.0, min(88.0, score)), 1)


# ---------------------------------------------------------------- portefeuille-simulatie
PM_COLS = [
    "ts", "open", "high", "low", "close", "volume", "adx", "atr", "atr_pct", "atr_avg",
    "rsi", "ema20", "bbm", "bbl", "vsma", "h4c", "h4e50", "btc_drop", "breadth", "prev_high",
] + list(sigmod.MODULE_COLS)
_MK = len(PM_COLS)


def _empty_metrics():
    return {"trades": 0, "win_rate": 0.0, "max_dd_pct": 0.0, "profit_factor": None, "net_pnl_eur": 0.0, "net_pnl_pct": 0.0}


def build_portfolio_matrix(data):
    markets = sorted(data)
    mats = []
    for i, m in enumerate(markets):
        sub = sigmod.fill_module_sentinels(data[m][PM_COLS].copy())
        sub["btc_drop"] = sub["btc_drop"].fillna(0.0)
        sub["prev_high"] = sub["prev_high"].fillna(sub["high"])
        sub = sub.dropna(subset=["adx", "atr_avg", "vsma", "bbl", "h4c", "h4e50"])
        if sub.empty:
            continue
        arr = sub.to_numpy(dtype="float64")
        mats.append(np.hstack([arr, np.full((arr.shape[0], 1), float(i))]))
    if not mats:
        return None
    mat = np.vstack(mats)
    order = np.lexsort((mat[:, _MK], mat[:, 0]))
    mat = mat[order]
    return {"mat": mat, "markets": markets, "ts": mat[:, 0].copy()}
def _v2_initial_stop_mult(p, regime=None, stop_mult_override=None):
    if isinstance(p, str):
        try:
            p = json.loads(p)
        except Exception:
            p = {}
    if not isinstance(p, dict):
        p = {}
    base = float(p.get("atr_stop", 2.75) or 2.75)
    if stop_mult_override is not None:
        try:
            base = max(base, float(stop_mult_override))
        except (TypeError, ValueError):
            pass
    if regime in ("RANGE", "REBOUND", "BOLLINGER_DIP"):
        return max(base, 3.10)
    return max(base, 2.35)
def _v2_evaluate_position_step(
    entry, high_seen, stop, price, low_px, high_px, atr_v, rsi_v, bbm_v, prev_high_v,
    regime, bars_held, p, fng_score=50, breadth_pct=50.0, trail_mult=1.0,
    rsi_exit_shift=0.0, tick_pct=0.0, expected_upside_pct=1.0, max_hold_bars=None,
):
    """Gedeelde V2 stop- en exit-logica voor zowel simulatie als live/paper."""
    hi = max(float(high_seen or entry), float(high_px or price), float(price))
    stop = float(stop or 0.0)
    e = float(entry)
    px = float(price)
    lo = float(low_px if low_px is not None else px)
    atr_safe = float(atr_v) if (atr_v and math.isfinite(atr_v) and atr_v > 0) else (e * 0.01)

    gain_pct = (px / e - 1.0) * 100.0
    peak_gain_pct = (hi / e - 1.0) * 100.0

    fearful = int(fng_score or 50) <= 25 or (
        breadth_pct is not None and math.isfinite(float(breadth_pct)) and 0 <= float(breadth_pct) < 25.0
    )
    be_trig = min(float(p.get("be_trigger_pct", 1.5)), 1.10) if fearful else float(p.get("be_trigger_pct", 1.5))
    be_lock_pct = max(float(p.get("be_lock_pct", 0.75)), 0.75)

    if peak_gain_pct >= be_trig:
        stop = max(stop, e * (1.0 + be_lock_pct / 100.0))
    if peak_gain_pct >= 1.25:
        stop = max(stop, e * 1.0055)
    if peak_gain_pct >= 3.80:
        stop = max(stop, e * 1.0240)

    trail_scale = 0.92 if peak_gain_pct >= 2.5 else 1.0
    trail_floor = 2.45 if regime in ("RANGE", "REBOUND", "BOLLINGER_DIP") else 2.25
    eff_trail = max(float(p.get("atr_trail", 2.35)), trail_floor) * float(trail_mult or 1.0) * trail_scale
    trail_stop = hi - eff_trail * atr_safe
    if math.isfinite(trail_stop):
        stop = max(stop, trail_stop)

    eff_rsi_exit = min(90.0, max(66.0, float(p.get("rsi_exit", 77.0)) + float(rsi_exit_shift or 0.0)))
    max_bars = int(max_hold_bars if max_hold_bars is not None else p.get("max_hold_bars", 96))

    stale_trade = (
        (bars_held >= max_bars and peak_gain_pct < be_lock_pct)
        or (bars_held >= max(16, int(max_bars * 0.75)) and peak_gain_pct < 0.35 and gain_pct <= -1.25)
    )
    prev_high_exit = (
        regime in ("RANGE", "REBOUND", "BOLLINGER_DIP")
        and float(expected_upside_pct or 0.0) < 2.0
        and float(prev_high_v or 0.0) > 0
        and float(high_px or px) > float(prev_high_v)
        and gain_pct >= max(0.85, be_lock_pct)
    )

    exit_reason = None
    if stop > 0 and lo <= stop:
        exit_reason = "trailing_stop" if stop > e else "stop"
    elif stale_trade:
        exit_reason = "stale_trade_exit"
    elif prev_high_exit:
        exit_reason = "prev_high_exit"
    elif rsi_v >= eff_rsi_exit and gain_pct >= max(be_lock_pct, 0.80):
        exit_reason = "rsi_take_profit"
    elif gain_pct >= 1.85 and rsi_v >= (eff_rsi_exit - 4.0) and float(tick_pct or 0.0) <= -0.35:
        exit_reason = "momentum_take_profit"
    elif regime in ("RANGE", "REBOUND", "BOLLINGER_DIP") and bbm_v > 0 and px >= bbm_v and px >= e * (1.0 + be_lock_pct / 100.0):
        exit_reason = "bollinger_middle"

    return hi, stop, exit_reason, eff_rsi_exit


def simulate_portfolio_v2(pm, p, capital, size_pct, max_positions, min_order=6.0,
                          start_ts=None, end_ts=None, fee=FEE, slip=SLIP,
                          cooldown_sec=14400, use_filters=True, return_trades=False,
                          fng_score=50, use_bar_low_for_step=False, return_exits=False):
    if not pm:
        return _empty_metrics()
    mat, markets, ts_arr = pm["mat"], pm["markets"], pm["ts"]
    lo = 0 if start_ts is None else int(np.searchsorted(ts_arr, start_ts, side="left"))
    hi = len(ts_arr) if end_ts is None else int(np.searchsorted(ts_arr, end_ts, side="left"))

    cash = float(capital)
    peak, mdd = float(capital), 0.0
    positions, pending, cooldown_until, last_close = {}, {}, {}, {}
    pnls = []
    exit_counts: dict[str, int] = {}
    order_amt = max(float(min_order), capital * size_pct / 100.0)
    buy_mult = 1.0 + fee + slip
    sell_mult = 1.0 - fee - slip
    cooldown_ms = int(cooldown_sec * 1000)
    chunk = 20000
    has_mod = sigmod.uses_modules(p)
    entry_fn = sigmod.compile_entry(p) if has_mod else None

    for a in range(lo, hi, chunk):
        b = min(hi, a + chunk)
        for row in mat[a:b].tolist():
            ts = int(row[0])
            m = markets[int(row[_MK])]
            o, h, l, c = row[1], row[2], row[3], row[4]
            prev_c = last_close.get(m, o)
            tick_pct = ((c / prev_c - 1.0) * 100.0) if (prev_c and prev_c > 0) else 0.0
            last_close[m] = c

            pend = pending.pop(m, None)
            if (pend is not None and m not in positions and len(positions) < max_positions
                    and ts >= cooldown_until.get(m, 0) and ts - pend[2] <= 1_800_000 and o > 0):
                cost = order_amt * buy_mult
                if cash >= cost:
                    cash -= cost
                    stop_mult = _v2_initial_stop_mult(p, pend[1])
                    positions[m] = {
                        "entry": o, "qty": order_amt / o, "cost": cost,
                        "stop": o - stop_mult * pend[0], "hi": o, "regime": pend[1], "bars": 0,
                    }

            pos = positions.get(m)
            prev_h = row[19] if len(row) >= _MK else h
            if pos is not None:
                e = pos["entry"]
                pos["bars"] = pos.get("bars", 0) + 1
                bdt = row[18] if row[18] == row[18] else 50.0
                if pos["stop"] > 0 and l <= pos["stop"]:
                    px = min(pos["stop"], o)
                    proceeds = pos["qty"] * px * sell_mult
                    pnl = proceeds - pos["cost"]
                    cash += proceeds
                    pnls.append(pnl)
                    ex_reason = "trailing_stop" if pos["stop"] > e else "stop"
                    exit_counts[ex_reason] = exit_counts.get(ex_reason, 0) + 1
                    if pnl < 0:
                        cooldown_until[m] = ts + cooldown_ms
                    del positions[m]
                else:
                    bbu_est = float(row[12]) + 2.0 * abs(float(row[12]) - float(row[13])) if (row[12] == row[12] and row[13] == row[13]) else c
                    exp_up = max(0.0, (bbu_est - c) / c * 100.0) if c > 0 else 0.0
                    hi_new, stop_new, exit_reason, _ = _v2_evaluate_position_step(
                        entry=e,
                        high_seen=pos["hi"],
                        stop=pos["stop"],
                        price=c,
                        low_px=(l if use_bar_low_for_step else c),
                        high_px=h,
                        atr_v=row[7],
                        rsi_v=row[10],
                        bbm_v=row[12],
                        prev_high_v=prev_h,
                        regime=pos["regime"],
                        bars_held=pos["bars"],
                        p=p,
                        fng_score=fng_score,
                        breadth_pct=bdt,
                        tick_pct=tick_pct,
                        expected_upside_pct=exp_up,
                    )
                    pos["hi"] = hi_new
                    pos["stop"] = stop_new
                    if exit_reason is not None:
                        proceeds = pos["qty"] * c * sell_mult
                        pnl = proceeds - pos["cost"]
                        cash += proceeds
                        pnls.append(pnl)
                        exit_counts[exit_reason] = exit_counts.get(exit_reason, 0) + 1
                        if pnl < 0 and exit_reason in ("stop", "trailing_stop", "stale_trade_exit"):
                            cooldown_until[m] = ts + cooldown_ms
                        del positions[m]

            if m not in positions and ts >= cooldown_until.get(m, 0):
                bdt = row[18]
                breaker = row[8] > 2.5 * row[9] or row[17] < -1.5
                reg, ok = classify_fast(row[6], row[15] > row[16], breaker, c, row[11], row[10],
                                        row[5], row[14], row[13], p, bdt)
                if has_mod and not breaker and row[15] > row[16]:
                    reg, ok, _tag = entry_fn(reg, ok, c, row[6], row[10], (row[5] / row[14]) if row[14] > 0 else 0.0,
                                             row[12], row[11], row[20:_MK])
                if ok and use_filters and reg == "TREND" and bdt == bdt and bdt < 15.0:
                    ok = False
                if ok:
                    pending[m] = (row[7], reg, ts)

            eq = cash
            for km, ps in positions.items():
                eq += ps["qty"] * last_close.get(km, ps["entry"])
            if eq > peak:
                peak = eq
            else:
                dd = eq / peak - 1.0
                if dd < mdd:
                    mdd = dd

    open_at_end = len(positions)
    for km, ps in positions.items():
        proceeds = ps["qty"] * last_close.get(km, ps["entry"]) * sell_mult
        pnls.append(proceeds - ps["cost"])
        cash += proceeds
    if peak > 0:
        mdd = min(mdd, cash / peak - 1.0)

    n = len(pnls)
    wins = sum(1 for x in pnls if x > 0)
    gw = sum(x for x in pnls if x > 0)
    gl = -sum(x for x in pnls if x < 0)
    tot = sum(pnls)
    out = {
        "trades": n,
        "win_rate": round(wins / n * 100, 1) if n else 0.0,
        "max_dd_pct": round(_fin(mdd * 100), 2),
        "profit_factor": round(gw / gl, 2) if gl > 0 else None,
        "net_pnl_eur": round(_fin(tot), 2),
        "net_pnl_pct": round(_fin(tot / capital * 100), 2) if capital else 0.0,
        "cvar_95_eur": compute_cvar(pnls, alpha=0.05),
        "open_at_end": open_at_end,
    }
    if return_exits:
        out["exit_reasons"] = exit_counts
    if return_trades:
        out["trade_pnls"] = [float(x) for x in pnls]
    return out

class TradingEngine:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self.lock = threading.RLock()
        self._bt_lock = threading.Lock()
        self.mode = os.getenv("TRADING_MODE", "paper").lower()
        self.start_capital = float(os.getenv("START_CAPITAL_EUR", "200.0"))
        self.position_pct = float(os.getenv("POSITION_SIZE_PCT", "5.0"))
        self.min_order = float(os.getenv("MIN_ORDER_EUR", "6.0"))
        self.max_positions = max(1, min(15, int(os.getenv("MAX_OPEN_TRADES", os.getenv("MAX_OPEN_POSITIONS", "15")))))
        self.max_daily_loss = float(os.getenv("MAX_DAILY_LOSS_PCT", "5.0"))
        self.ntfy_topic = os.getenv("NTFY_TOPIC", "").strip()
        self.ntfy_server = os.getenv("NTFY_SERVER", "https://ntfy.sh").strip().rstrip("/")
        self.default_markets = _csv(
            "DEFAULT_MARKETS",
            "BTC-EUR,ETH-EUR,SOL-EUR,XRP-EUR,ADA-EUR,LINK-EUR,AVAX-EUR,DOT-EUR,SUI-EUR",
        )
        self.auto_detect = _bool("AUTO_DETECT_HOLDINGS", "true")
        self.excluded = set(_csv("EXCLUDED_MARKETS", "SHIB-EUR"))
        if _HAS_QUANT_SUITE:
            self.excluded |= set(DEFAULT_EXCLUDED_COINS)
        self.scan_all_eur = _bool("SCAN_ALL_EUR_MARKETS", "true")
        self.scan_workers = max(2, min(16, int(os.getenv("SCAN_WORKERS", "12"))))
        self.scan_batch_size = max(10, min(80, int(os.getenv("SCAN_BATCH_SIZE", "60"))))
        self.markets_cache_ttl = max(120, int(os.getenv("MARKETS_CACHE_TTL_SEC", "600")))
        self.h4_cache_ttl = max(60, int(os.getenv("H4_CACHE_TTL_SEC", "300")))
        self.fast_tick_sec = max(1.0, float(os.getenv("FAST_TICK_SEC", "1.5")))
        self.scan_interval = max(20, int(os.getenv("SCAN_INTERVAL_SEC", "60")))
        self.news_interval_sec = max(300, int(os.getenv("NEWS_INTERVAL_SEC", "900")))
        self.auto_trade = _bool("AUTO_TRADE_ENABLED", "true")
        self.auto_ai_every_n_trades = max(1, int(os.getenv("AUTO_AI_EVERY_N_TRADES", "6")))
        self.auto_ai_interval_sec = max(900, int(os.getenv("AUTO_AI_INTERVAL_SEC", "21600")))
        self.auto_ai_batch_count = max(1, min(3, int(os.getenv("AUTO_AI_BATCH_COUNT", "2"))))
        self.auto_factory_enabled = _bool("AUTO_FACTORY_ENABLED", "true")
        self.auto_factory_interval_sec = max(900, int(os.getenv("AUTO_FACTORY_INTERVAL_SEC", "21600")))
        self.auto_factory_iterations = max(40, min(400, int(os.getenv("AUTO_FACTORY_ITERATIONS", "120"))))
        self.coin_stop_cooldown_sec = max(1800, int(os.getenv("COIN_STOP_COOLDOWN_SEC", "14400")))
        self.reentry_cooldown_sec = max(0, int(os.getenv("REENTRY_COOLDOWN_SEC", "1800")))
        self.allow_stablecoins = _bool("ALLOW_STABLECOINS", "false")
        self.backtest_bars = max(1500, min(20000, int(os.getenv("BACKTEST_BARS", "8000"))))
        self.loss_pressure_days = max(1, int(os.getenv("LOSS_PRESSURE_DAYS", "7")))
        self.loss_pressure_pct = float(os.getenv("LOSS_PRESSURE_PCT", "0.2"))
        self.max_candidates = max(3, int(os.getenv("MAX_CANDIDATES", "8")))
        self.max_hold_hours = max(2.0, float(os.getenv("MAX_HOLD_HOURS", str(MAX_HOLD_HOURS))))
        self.max_spread_pct = max(0.1, float(os.getenv("MAX_SPREAD_PCT", str(MAX_SPREAD_PCT))))
        self.min_tick_price = max(0.0, float(os.getenv("MIN_TICK_PRICE_EUR", str(MIN_TICK_PRICE_EUR))))
        self.watch_risk_coins = set(_csv("WATCH_RISK_COINS", ",".join(sorted(WATCH_RISK_COINS))))
        self.max_portfolio_beta = max(3.0, float(os.getenv("MAX_PORTFOLIO_BETA", "12.0")))

        self.gate = {
            "min_trades": int(os.getenv("GATE_MIN_TRADES", "30")),
            "min_holdout_trades": int(os.getenv("GATE_MIN_HOLDOUT_TRADES", "8")),
            "min_pf": float(os.getenv("GATE_MIN_PF", "1.15")),
            "max_dd": abs(float(os.getenv("GATE_MAX_DD_PCT", "10"))),
            "min_folds": int(os.getenv("GATE_MIN_FOLDS_POSITIVE", "3")),
            "neighbors": max(0, int(os.getenv("GATE_NEIGHBORS", "6"))),
            "neighbor_min_frac": float(os.getenv("GATE_NEIGHBOR_MIN_FRAC", "0.6")),
            "bootstrap_pctl": float(os.getenv("GATE_BOOTSTRAP_PCTL", "10")),
            "require_bootstrap": _bool("GATE_REQUIRE_BOOTSTRAP", "true"),
            "max_age_h": float(os.getenv("GATE_MAX_AGE_H", "12")),
            "min_edge_pct": float(os.getenv("GATE_MIN_EDGE_PCT", "0.0")),
            "max_validations": max(1, int(os.getenv("GATE_MAX_VALIDATIONS", "3"))),
            "max_holdout_looks": max(1, int(os.getenv("GATE_MAX_HOLDOUT_LOOKS", "3"))),
            "holdout_fresh_days": max(1.0, float(os.getenv("GATE_HOLDOUT_FRESH_DAYS", "14"))),
        }
        self.switch_cooldown_h = float(os.getenv("SWITCH_COOLDOWN_H", "72"))
        self.degrade_n = max(5, int(os.getenv("DEGRADE_MIN_TRADES", "15")))
        self.degrade_pct = abs(float(os.getenv("DEGRADE_MAX_LOSS_PCT", "3.0")))

        # Beurs-stops (punt 2): alleen actief in live-modus
        self.exchange_stops = _bool("EXCHANGE_STOPS", "true")
        self.exch_stop_min_step_pct = max(0.05, float(os.getenv("EXCH_STOP_MIN_STEP_PCT", "0.30")))
        self.exch_stop_sync_sec = max(3.0, float(os.getenv("EXCH_STOP_SYNC_SEC", "10")))
        self.price_sig_digits = max(3, int(os.getenv("PRICE_SIG_DIGITS", "5")))
        self.operator_id = os.getenv("BITVAVO_OPERATOR_ID", "").strip()
        self._exch_stop_last_sync = 0.0
        # Reconciliatie-bewaking (punt 3)
        self.recon_pause_enabled = _bool("RECON_PAUSE_ENABLED", "true")
        self.recon_pause_after_sec = max(0.0, float(os.getenv("RECON_PAUSE_AFTER_SEC", "120")))
        self._recon_bad_since = 0.0
        # Evolution Lab (zelfverbetering van strategieën en toernooi-bots)
        self.auto_evolve_enabled = _bool("AUTO_EVOLVE_ENABLED", "true")
        self.auto_evolve_interval_sec = max(1800, int(os.getenv("AUTO_EVOLVE_INTERVAL_SEC", "21600")))
        self._evolve_running = False
        self._bot_params_cache = None
        self._bot_params_cache_ts = 0.0
        self._btc_roc48 = 0.0
        self.evolver = evolution.StrategyEvolver(self, sys.modules[__name__]) if evolution else None

        self._eur_markets_cache = (0.0, [])
        self._eur_markets_retry_at = 0.0
        self._coin_exit_times = {}
        self._last_tick_ts = 0.0
        self._rate_warned_at = 0.0
        self._h4_cache = {}
        self._bt_cache = None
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
        self._scan_thread = None
        self.friday_desk = None
        self.catalyst_scanner = CatalystScanner() if _HAS_CATALYST and CatalystScanner else None
        self.funnel_tracker = FunnelTracker() if _HAS_CATALYST and FunnelTracker else None
        self._init_db()
        try:
            self._coin_stop_times = {k: float(v) for k, v in json.loads(self._get("coin_stop_times", "{}") or "{}").items()}
        except Exception:
            self._coin_stop_times = {}

    def _conn(self):
        c = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA busy_timeout=30000")
        except sqlite3.Error as e:
            log_swallowed("db.pragma", e)
        return c

    def _exec_write(self, fn):
        """Voert een schrijffunctie `fn(conn)` atomair uit onder `self.lock` met `BEGIN IMMEDIATE`."""
        with self.lock:
            c = self._conn()
            try:
                c.execute("BEGIN IMMEDIATE")
                res = fn(c)
                c.commit()
                return res
            except Exception:
                try:
                    c.rollback()
                except sqlite3.Error as e2:
                    log_swallowed("db.rollback", e2)
                raise
            finally:
                c.close()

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
                ("trades", "cost_eur", "REAL"),
                ("trades", "exch_stop_id", "TEXT"),
                ("trades", "exch_stop_price", "REAL"),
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
            saved_cap = c.execute("SELECT value FROM state WHERE key='start_capital'").fetchone()
            if saved_cap and saved_cap["value"] is not None:
                try:
                    sc_val = float(saved_cap["value"])
                    if sc_val > 0:
                        self.start_capital = sc_val
                except (TypeError, ValueError):
                    pass
            else:
                c.execute("INSERT INTO state VALUES('start_capital',?)", (str(self.start_capital),))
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
        if not c.execute("SELECT value FROM state WHERE key='tournament_standings'").fetchone():
            initial_standings = [
                {
                    "id": bot_id,
                    "name": cfg["name"],
                    "kind": cfg.get("kind", "tech"),
                    "equity": round(per_bot, 2),
                    "day_pnl_pct": 0.0,
                    "open_count": 0,
                    "open_markets": [],
                    "open_details": [],
                    "closed_trades": 0,
                    "wins": 0,
                    "cake_days": 0,
                    "has_cake": False,
                }
                for bot_id, cfg in TOURNAMENT_BOTS.items()
            ]
            c.execute("INSERT OR REPLACE INTO state VALUES('tournament_standings',?)", (json.dumps(initial_standings),))

    def _get(self, key, default=None):
        with self._conn() as c:
            r = c.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def _set(self, key, value):
        self._exec_write(lambda c: c.execute("INSERT OR REPLACE INTO state VALUES(?,?)", (key, str(value))))

    def _recent_logs(self, n=35):
        with self._conn() as c:
            rows = c.execute("SELECT ts,msg FROM logs ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [f"{r['ts']} {r['msg']}" for r in reversed(rows)]

    def _push_phone_notification(self, title, body):
        if not self.ntfy_topic:
            return
        url = f"{self.ntfy_server}/{self.ntfy_topic}"
        try:
            url = require_https(url, "ntfy-server")
        except ValueError as e:
            self._say(f"ntfy-push geweigerd: {e}")
            return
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
        except Exception as e:
            self._say(f"ntfy-push mislukt: {e}")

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
        print(f"[engine] {line}", flush=True)
        with self.lock:
            self.log.append(line)
            self.log = self.log[-60:]
        try:
            with self.lock, self._conn() as c:
                c.execute("INSERT INTO logs(ts,msg) VALUES(?,?)", (now_iso(), msg))
                c.execute("DELETE FROM logs WHERE id <= (SELECT MAX(id) FROM logs) - 500")
        except sqlite3.Error as e:
            log_swallowed("db.log_write", e)

    def active_strategy(self):
        with self._conn() as c:
            r = c.execute("SELECT * FROM strategies WHERE status='active' ORDER BY version DESC LIMIT 1").fetchone()
        return r["version"], sanitize_params(json.loads(r["params"]))

    # ------------------------------------------------------------------ nieuws
    def _classify_news_item(self, title, default_sphere, valid_markets):
        low = title.lower()
        words = set(re.findall(r"[a-z0-9]+", low))

        best_sphere = default_sphere
        best_hits = 0
        for sp, kws in SPHERE_KEYWORDS.items():
            hits = keyword_hits(kws, low, words)
            if hits > best_hits:
                best_hits = hits
                best_sphere = sp

        pos_hits = keyword_hits(POSITIVE_WORDS, low, words)
        neg_hits = keyword_hits(NEGATIVE_WORDS, low, words)
        raw_score = pos_hits - neg_hits
        sentiment = max(-2, min(2, raw_score))
        impact = "HOOG" if (abs(raw_score) >= 2 or best_hits >= 2) else "NORMAAL"

        matched_market = "BTC-EUR"
        for alias, sym in COIN_ALIASES.items():
            if alias.lower() in words and f"{sym}-EUR" in valid_markets:
                matched_market = f"{sym}-EUR"
                break
        if matched_market == "BTC-EUR":
            upper_tokens = set(re.findall(r" [A-Z0-9]{3,6} ", title))
            for m in valid_markets:
                sym = m.split("-")[0]
                if len(sym) >= 3 and sym in upper_tokens:
                    matched_market = m
                    break

        return best_sphere, matched_market, sentiment, impact

    def refresh_news(self, force=False):
        now = time.time()
        if not force and (now - self._news_last_fetch) < self.news_interval_sec:
            return
        self._news_last_fetch = now
        valid_markets = set(self.known_markets())
        new_count = 0

        for feed in NEWS_FEEDS:
            try:
                req = urllib.request.Request(require_https(feed["url"], "nieuwsfeed"), headers={"User-Agent": "bitvavo-news-radar/1.0"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    xml_bytes = r.read(MAX_FEED_BYTES + 1)
                if len(xml_bytes) > MAX_FEED_BYTES:
                    raise ValueError("nieuwsfeed te groot")
                root = parse_feed_xml(xml_bytes)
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
            except Exception as e:
                log_swallowed("news.feed:" + str(feed.get("source")), e)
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
            "active_6h_total": len(active_rows),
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

        with self.lock:
            valid = [s for s in self.last_signals.values() if isinstance(s, dict) and "price" in s]
        total = len(valid)
        uptrend_cnt = sum(1 for s in valid if s.get("trend_4h"))
        trend_cnt = sum(1 for s in valid if s.get("regime") == "TREND")
        range_cnt = sum(1 for s in valid if s.get("regime") == "RANGE")
        breadth_pct = round(uptrend_cnt / total * 100, 1) if total else 0.0

        score = fng["score"]
        if score <= 24:
            stance = "Extreme Fear: defensief op breakouts, alert op range-dips"
            trail_mult, rsi_exit_shift = 0.96, -1.5
        elif score <= 44:
            stance = "Fear: selectief instappen bij 4H-uptrend bevestiging"
            trail_mult, rsi_exit_shift = 0.98, 0.0
        elif score <= 55:
            stance = "Neutraal: standaard regime-regels actief"
            trail_mult, rsi_exit_shift = 1.00, 0.0
        elif score <= 74:
            stance = "Greed (positief momentum): winsten laten doorlopen"
            trail_mult, rsi_exit_shift = 1.12, 2.0
        else:
            stance = "Extreme Greed (oververhitting): winsten sneller beschermen"
            trail_mult, rsi_exit_shift = 0.90, -2.5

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

    # ------------------------------------------------------------------ marktdata
    def _http(self, url, retries=2, timeout=8, essential=False):
        url = require_https(url, "api-url")
        bitvavo = url.startswith(API)
        req = urllib.request.Request(url, headers={"User-Agent": "trading-engine/3.0"})
        for attempt in range(retries + 1):
            if bitvavo:
                RATE_GUARD.check(essential=essential)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    if bitvavo:
                        RATE_GUARD.update(r.headers)
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if bitvavo:
                    RATE_GUARD.update(e.headers or {})
                    body = ""
                    try:
                        body = e.read().decode("utf-8", "ignore")
                    except Exception as e2:
                        log_swallowed("http.error_body", e2)
                    if e.code == 429 or '"errorCode":105' in body.replace(" ", ""):
                        left = RATE_GUARD.on_limit_error(body)
                        if time.time() - self._rate_warned_at > 60:
                            self._rate_warned_at = time.time()
                            self._say(f"Bitvavo rate-limit bereikt: alle API-calls {left:.0f}s gepauzeerd")
                        raise RuntimeError(f"Bitvavo rate-limit (pauze {left:.0f}s)") from e
                raise
            except Exception:
                if attempt < retries:
                    time.sleep(0.25 * (attempt + 1))
                    continue
                raise

    def candles(self, market, limit=100, interval="15m", end=None):
        url = f"{API}/{market}/candles?interval={interval}&limit={limit}" + (f"&end={end}" if end else "")
        raw = self._http(url, retries=0, timeout=4)
        if not raw:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
        df = df.astype({"ts": "int64", "open": float, "high": float, "low": float, "close": float, "volume": float})
        return df.sort_values("ts").reset_index(drop=True)

    def _cached_4h_row(self, market):
        now = time.time()
        with self.lock:
            entry = self._h4_cache.get(market)
        if entry and now - entry[0] < self.h4_cache_ttl:
            return entry[1]
        d4 = add_4h_indicators(self.candles(market, 60, "4h"))
        if len(d4) < 2:
            raise ValueError(f"Te weinig 4H-candles voor {market}")
        h4 = d4.iloc[-2]
        c4 = _fin(h4.close, 0.0)
        e50 = _fin(h4.ema50, 0.0)
        e200 = _fin(h4.ema200, 0.0)
        row = {
            "trend_4h": bool(c4 > 0 and e50 > 0 and c4 > e50),
            "ema50_4h": round(e50, 4),
            "ema200_4h": round(e200, 4),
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
        if cached and now < self._eur_markets_retry_at:
            return [m for m in cached if m not in self.excluded]
        if not cached and now < self._eur_markets_retry_at:
            return [m for m in self.default_markets if m not in self.excluded]
        try:
            raw = self._http(f"{API}/markets", retries=0, timeout=10)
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
            self._eur_markets_retry_at = now + 120
            self._say(f"Kon alle EUR-markten niet ophalen: {e}" + (" (vorige lijst gebruikt)" if cached else ""))
        if cached:
            return [m for m in cached if m not in self.excluded]
        return [m for m in self.default_markets if m not in self.excluded]

    def known_markets(self):
        """Marktlijst zonder netwerkcall (voor dashboard/status)."""
        cached = self._eur_markets_cache[1] if self.scan_all_eur else []
        ms = list(cached or self.default_markets)
        for t in self.open_trades():
            if t["market"] not in ms:
                ms.append(t["market"])
        return [m for m in ms if m not in self.excluded]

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
    def _apply_reconcile_guard(self, hard):
        """Pauzeert nieuwe instappen (live) als een harde afwijking >= recon_pause_after_sec aanhoudt."""
        if self.mode != "live" or not self.recon_pause_enabled:
            return
        now = time.time()
        if not hard:
            self._recon_bad_since = 0.0
            return
        if not self._recon_bad_since:
            self._recon_bad_since = now
        if (now - self._recon_bad_since) >= self.recon_pause_after_sec and self._get("recon_blocked") != "1":
            reason = "; ".join(hard)[:300]
            self._set("recon_blocked", "1")
            self._set("recon_blocked_reason", reason)
            self._say(f"RECONCILIATIE: nieuwe instappen gepauzeerd - {reason}")
            self.notify(
                "reconcile_block", "SYSTEM", "INSTAPPEN GEPAUZEERD (reconciliatie)",
                f"{reason}. Los het verschil op en hervat handmatig.", cooldown_sec=600,
            )

    def _reconcile_state_locked(self, prices=None):
        prices = prices or {}
        open_list = self.open_trades()
        open_cost = sum(self._trade_cost(t) for t in open_list)
        db_cash = self.cash()
        with self._conn() as c:
            closed_pnl = float(
                c.execute("SELECT COALESCE(SUM(pnl_eur), 0.0) AS s FROM trades WHERE status='closed'").fetchone()["s"] or 0.0
            )
            dup_markets = [
                r["market"]
                for r in c.execute(
                    "SELECT market, COUNT(*) AS n FROM trades WHERE status='open' GROUP BY market HAVING n > 1"
                ).fetchall()
            ]
            dep_row = c.execute("SELECT value FROM state WHERE key='deposited_eur'").fetchone()
            off_row = c.execute("SELECT value FROM state WHERE key='reconcile_cash_offset'").fetchone()
        deposited_eur = float(dep_row["value"]) if dep_row and dep_row["value"] is not None else 0.0
        if off_row and off_row["value"] is not None:
            cash_offset = float(off_row["value"])
        else:
            raw_expected = round(float(self.start_capital) + closed_pnl - open_cost, 2)
            cash_offset = round(db_cash - raw_expected, 2)
        expected_cash_approx = round(float(self.start_capital) + closed_pnl - open_cost + cash_offset, 2)
        cash_drift = round(db_cash - expected_cash_approx, 2)
        issues = []
        if db_cash < -0.01:
            issues.append(f"negatief cash-saldo ({db_cash:.2f} EUR)")
        if dup_markets:
            issues.append(f"dubbele open trades op {', '.join(dup_markets)}")
        if abs(cash_drift) > max(2.0, self.start_capital * 0.02):
            issues.append(f"cash-afwijking {cash_drift:+.2f} EUR t.o.v. startkapitaal+PNL-open_kosten")

        exchange_checks = {}
        if self.mode == "live" and os.getenv("BITVAVO_API_KEY"):
            try:
                balances = self._client().balance({})
                if isinstance(balances, list):
                    bal_map = {str(b.get("symbol", "")).upper(): b for b in balances}
                    eur_row = bal_map.get("EUR") or {}
                    ex_eur = _fin(eur_row.get("available"), 0.0) + _fin(eur_row.get("inOrder"), 0.0)
                    exchange_checks["exchange_eur"] = round(ex_eur, 2)
                    exchange_checks["eur_diff"] = round(ex_eur - db_cash, 2)
                    if abs(ex_eur - db_cash) > 2.0:
                        issues.append(f"Bitvavo EUR ({ex_eur:.2f}) wijkt af van DB cash ({db_cash:.2f})")
                    for t in open_list:
                        sym = str(t["market"]).split("-")[0]
                        b_item = bal_map.get(sym) or {}
                        ex_qty = _fin(b_item.get("available"), 0.0) + _fin(b_item.get("inOrder"), 0.0)
                        db_qty = _fin(t.get("qty"), 0.0)
                        if db_qty > 0 and abs(ex_qty - db_qty) / db_qty > 0.05:
                            issues.append(f"{t['market']}: exchange qty {ex_qty:.6f} vs DB {db_qty:.6f}")
            except Exception as e:
                exchange_checks["error"] = str(e)

        hard = [
            i for i in issues
            if i.startswith(("negatief cash", "dubbele open trades", "Bitvavo EUR")) or "exchange qty" in i
        ]
        self._apply_reconcile_guard(hard)
        if issues:
            self.notify("reconcile", "SYSTEM", "RECONCILIATIE-AFWIJKING", "; ".join(issues), cooldown_sec=1800)

        return {
            "ok": len(issues) == 0,
            "mode": self.mode,
            "db_cash": round(db_cash, 2),
            "open_cost_eur": round(open_cost, 2),
            "expected_cash_approx": expected_cash_approx,
            "cash_drift_eur": cash_drift,
            "issues": issues,
            **exchange_checks,
        }

    def deposit_eur(self, amount=400.0, note="Handmatige bijstorting"):
        """Verhoogt het beschikbare EUR-saldo met `amount` zonder bestaande trades te wissen."""
        amt = round(_fin(amount, 0.0), 2)
        if amt <= 0:
            raise ValueError("Bijstortbedrag moet groter zijn dan 0.")

        def _commit_deposit(c):
            cur_row = c.execute("SELECT value FROM state WHERE key='cash'").fetchone()
            cur_cash = float(cur_row["value"]) if cur_row and cur_row["value"] is not None else float(self.start_capital)
            new_cash = round(cur_cash + amt, 2)
            self.start_capital = round(float(self.start_capital) + amt, 2)
            c.execute("INSERT OR REPLACE INTO state VALUES('cash',?)", (str(new_cash),))
            c.execute("INSERT OR REPLACE INTO state VALUES('start_capital',?)", (str(self.start_capital),))
            cur_dep = c.execute("SELECT value FROM state WHERE key='deposited_eur'").fetchone()
            new_dep = round((float(cur_dep["value"]) if cur_dep and cur_dep["value"] is not None else 0.0) + amt, 2)
            c.execute("INSERT OR REPLACE INTO state VALUES('deposited_eur',?)", (str(new_dep),))
            cur_day_eq = c.execute("SELECT value FROM state WHERE key='day_equity'").fetchone()
            if cur_day_eq and cur_day_eq["value"] is not None:
                new_day_eq = round(float(cur_day_eq["value"]) + amt, 6)
                c.execute("INSERT OR REPLACE INTO state VALUES('day_equity',?)", (str(new_day_eq),))
            bots_row = c.execute("SELECT value FROM state WHERE key='tournament_bots'").fetchone()
            if bots_row and bots_row["value"]:
                bots = json.loads(bots_row["value"])
                if bots:
                    per_bot = round(amt / len(bots), 4)
                    for b in bots.values():
                        b["cash"] = round(float(b.get("cash", 0.0)) + per_bot, 4)
                        b["day_equity"] = round(float(b.get("day_equity", 0.0)) + per_bot, 4)
                    c.execute("INSERT OR REPLACE INTO state VALUES('tournament_bots',?)", (json.dumps(bots),))
            return new_cash

        new_cash = self._exec_write(_commit_deposit)
        self._say(f"Bijstorting verwerkt: +€{amt:.2f} ({note}) -> nieuw cash-saldo €{new_cash:.2f}")
        return {
            "ok": True,
            "added_eur": amt,
            "cash": new_cash,
            "start_capital": self.start_capital,
            "note": note,
        }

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

    # ------------------------------------------------------------------ toernooi
    def _bot_params(self, bot_id, cfg):
        """Parameters van een toernooi-bot: geëvolueerde versie uit de database, anders de standaard."""
        now = time.time()
        if self._bot_params_cache is None or (now - self._bot_params_cache_ts) > 30.0:
            try:
                raw = json.loads(self._get("tournament_params", "{}") or "{}")
                self._bot_params_cache = raw if isinstance(raw, dict) else {}
            except Exception as e:
                log_swallowed("tournament.params", e)
                self._bot_params_cache = {}
            self._bot_params_cache_ts = now
        ov = self._bot_params_cache.get(bot_id)
        if isinstance(ov, dict):
            return sanitize_params({**ov, "engine": V2_ENGINE})
        return cfg["params"]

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
            p = self._bot_params(bot_id, cfg)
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
                    bot_mod = sigmod.uses_modules(p) and sig.get("_mv") is not None
                    if reg == "PAUSE" and not bot_mod:
                        continue
                    rsi_v, adx_v = sig.get("rsi"), sig.get("adx")
                    if rsi_v is None or adx_v is None:
                        continue
                    ok_trend = reg == "TREND" and adx_v >= p["adx_trend"] and p["rsi_trend_min"] <= rsi_v <= p["rsi_trend_max"]
                    ok_range = reg == "RANGE" and adx_v < p["adx_range"] and rsi_v <= p["rsi_range_max"]
                    if bot_mod:
                        reg_v, ok_v, _tag = sigmod.vote_entry(
                            p, reg, bool(ok_trend or ok_range), float(sig["price"]), float(adx_v), float(rsi_v),
                            float(sig.get("vol_ratio") or 0.0), float(sig.get("_bbm") or sig.get("bbm") or 0.0),
                            float(sig.get("ema20") or 0.0), sig["_mv"], bool(sig.get("_up", True)),
                            bool(sig.get("_breaker", False)),
                        )
                        ok_trend, ok_range, reg = bool(ok_v and reg_v == "TREND"), bool(ok_v and reg_v != "TREND"), reg_v
                        if not ok_v:
                            continue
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
            rows = json.loads(self._get("tournament_standings", "[]") or "[]")
            if rows:
                return rows
        except Exception:
            rows = []
        try:
            with self.lock, self._conn() as c:
                self._init_tournament_state_locked(c)
            return json.loads(self._get("tournament_standings", "[]") or "[]")
        except Exception:
            return rows or []

    # ------------------------------------------------------------------ orders / administratie
    @staticmethod
    def _fill_info(res, market):
        try:
            base, quote = market.split("-")
            fb = float(res.get("filledAmount") or 0.0)
            fq = float(res.get("filledAmountQuote") or 0.0)
            if fb <= 0 or fq <= 0:
                return None
            fee = float(res.get("feePaid") or 0.0)
            fcur = str(res.get("feeCurrency") or "").upper()
            fee_q = fee if fcur == quote else 0.0
            fee_b = fee if fcur == base else 0.0
            return {
                "price": fq / fb,
                "qty": max(0.0, fb - fee_b),
                "spent": fq + fee_q,
                "received": fq - fee_q,
                "fee_quote": fee_q,
            }
        except (TypeError, ValueError, AttributeError):
            return None

    @staticmethod
    def _trade_cost(t):
        c = float(t.get("cost_eur") or 0.0)
        return c if c > 0 else float(t["qty"]) * float(t["entry_price"]) * (1.0 + FEE)

    def _volatility_size_mult(self, sig):
        """Schaalt positiegrootte omlaag bij hoge volatiliteit (sigma / ATR%) en hoge BTC-beta."""
        if not isinstance(sig, dict):
            return 1.0
        sigma = _fin(sig.get("sigma_pct"), 0.0)
        atr_pct = _fin(sig.get("atr_pct"), 0.0)
        ref = sigma if sigma > 0 else atr_pct
        if ref <= 0:
            return 1.0
        # Target 15m vol ~0.85%: hogere volatiliteit krijgt proportioneel kleinere positie
        vol_ratio = 0.85 / ref
        beta_v = _fin(sig.get("beta_btc"), 1.15)
        # Bij beta > 1.35 zacht omlaag schalen zodat hoog-beta coins niet overwegen
        beta_adj = 1.0 / (1.0 + max(0.0, beta_v - 1.35) * 0.35)
        return round(max(0.50, min(1.20, vol_ratio * beta_adj)), 3)    

    def _cvar_risk_mult(self, nominal_order_eur):
        """Schaalt positiegrootte omlaag op basis van gerealiseerde CVaR-95% van recente gesloten trades."""
        try:
            with self._conn() as c:
                rows = c.execute(
                    "SELECT pnl_eur FROM trades WHERE status='closed' AND pnl_eur IS NOT NULL ORDER BY id DESC LIMIT 30"
                ).fetchall()
            if len(rows) < 10:
                return 1.0, None
            cvar_95 = compute_cvar([float(r["pnl_eur"]) for r in rows], alpha=0.05)
            if cvar_95 is None or cvar_95 >= 0:
                return 1.0, cvar_95
            # Richtlijn: max 1.35% van de ordergrootte als verwacht staartverlies (CVaR-95%)
            budget = max(0.35, float(nominal_order_eur) * 0.0135)
            loss = abs(float(cvar_95))
            if loss <= budget:
                return 1.0, cvar_95
            mult = max(0.50, min(1.0, budget / loss))
            return round(mult, 3), cvar_95
        except Exception:
            return 1.0, None

    def _portfolio_beta_headroom(self, open_list, candidate_beta=1.2):
        """Bewakt totale BTC-beta-blootstelling van open posities zodat altcoins niet allemaal tegelijk de BTC-klap vangen."""
        tot_beta = 0.0
        for t in open_list:
            sig = self.last_signals.get(t["market"]) or {}
            b_val = _fin(sig.get("beta_btc"), 1.0 if t["market"] == "BTC-EUR" else 1.25)
            tot_beta += max(0.3, min(2.5, b_val))
        return (tot_beta + max(0.3, min(2.5, float(candidate_beta or 1.2)))) <= self.max_portfolio_beta

    def _execution_quality_ok(self, market, price):
        if price <= 0 or (self.min_tick_price > 0 and price < self.min_tick_price and market not in self.default_markets):
            return False, f"Koers €{price:.8f} onder tick-drempel"
        try:
            book = self._http(f"{API}/{market}/book?depth=1", retries=0, timeout=2.5)
            bids = (book or {}).get("bids") or []
            asks = (book or {}).get("asks") or []
            if bids and asks:
                best_bid = float(bids[0][0])
                best_ask = float(asks[0][0])
                if best_bid > 0 and best_ask >= best_bid:
                    spread_pct = (best_ask - best_bid) / best_bid * 100.0
                    if spread_pct > self.max_spread_pct:
                        return False, f"Spread te breed ({spread_pct:.2f}% > {self.max_spread_pct:.2f}%)"
        except Exception as e:
            log_swallowed("exec.orderbook", e)
            if self.mode == "live":
                return False, "orderboek niet beschikbaar (spreadcheck niet mogelijk)"
        return True, ""

    def _open(self, market, price, atr_v, version, p, equity, regime=None, sent=None, news_note="", size_mult=1.0, stop_mult_override=None):
        market = str(market).upper().strip()
        if not math.isfinite(float(price or 0.0)) or float(price) <= 0:
            return None
        sent = sent or self.get_sentiment_context()
        ok_exec, exec_reason = self._execution_quality_ok(market, price)
        if not ok_exec:
            self._say(f"Instap {market} overgeslagen ({regime or ''}): {exec_reason}")
            return None
        with self.lock:
            open_list = self.open_trades()
            if len(open_list) >= self.max_positions or any(t["market"] == market for t in open_list):
                return None
            sig = self.last_signals.get(market) or {}
            cand_beta = _fin(sig.get("beta_btc"), 1.0 if market == "BTC-EUR" else 1.25)
            if regime != "MANUAL" and not self._portfolio_beta_headroom(open_list, cand_beta):
                self._say(f"Instap {market} overgeslagen ({regime or ''}): portefeuille-beta plafond ({self.max_portfolio_beta:.1f}) bereikt")
                return None
            base_notional = max(equity * self.position_pct / 100.0, self.min_order)
            vol_mult = self._volatility_size_mult(sig)
            cvar_mult, _ = (1.0, None) if regime == "MANUAL" else self._cvar_risk_mult(base_notional)
            eff_mult = max(0.45, min(1.35, float(size_mult or 1.0) * vol_mult * cvar_mult))
            notional = max(base_notional * eff_mult, self.min_order)
            est_cost = notional * (1.0 + FEE)
           
            cur_cash = self.cash()
            if est_cost > cur_cash or notional < self.min_order:
                return None
            qty, entry, cost = notional / price, price, est_cost
            if self.mode == "live":
                try:
                    res = self._client().placeOrder(market, "buy", "market", self._ex_body({"amountQuote": f"{notional:.2f}"}))
                except Exception as e:
                    self._say(f"Live order fout {market}: {e}")
                    return None
                if not isinstance(res, dict) or "error" in res:
                    self._say(f"Live order fout {market}: {res.get('error') if isinstance(res, dict) else res}")
                    return None
                fi = self._fill_info(res, market)
                if fi and fi["qty"] > 0 and fi["price"] > 0:
                    qty, entry, cost = fi["qty"], fi["price"], fi["spent"]
                else:
                    self._say(f"Waarschuwing {market}: geen geldige fill-info in orderantwoord, kosten geschat")

            stop_mult = _v2_initial_stop_mult(p, regime, stop_mult_override=stop_mult_override)
            stop = entry - stop_mult * atr_v
            take = None if is_v2(p) else entry + p["atr_take"] * atr_v

            def _commit_open(c):
                cur_row = c.execute("SELECT value FROM state WHERE key='cash'").fetchone()
                db_cash = float(cur_row["value"]) if cur_row and cur_row["value"] is not None else float(self.start_capital)
                if cost > db_cash:
                    return False
                c.execute(
                    "INSERT INTO trades(market,side,mode,qty,entry_price,stop,stop_price,highest_price,take,status,"
                    "strategy_version,opened_at,regime,fng_score,fng_label,breadth_pct,cost_eur) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        market, "buy", self.mode, qty, entry, stop, stop, entry, take, "open",
                        version, now_iso(), regime, sent.get("fng_score"), sent.get("fng_label"),
                        sent.get("breadth_pct"), cost,
                    ),
                )
                c.execute("INSERT OR REPLACE INTO state VALUES('cash',?)", (str(round(max(0.0, db_cash - cost), 8)),))
                return True

            if not self._exec_write(_commit_open):
                return None
            if self.mode == "live":
                try:
                    with self._conn() as c_id:
                        row_id = c_id.execute(
                            "SELECT * FROM trades WHERE market=? AND status='open' ORDER BY id DESC LIMIT 1", (market,)
                        ).fetchone()
                    if row_id:
                        self._attach_exchange_stop(dict(row_id), stop)
                except Exception as e:
                    log_swallowed("open.exchange_stop", e)

        extra = f" · {news_note}" if news_note else ""
        msg = (
            f"KOOP {market} @ {entry:.4f} (€{notional:.2f}) {regime or ''} "
            f"[F&G {sent.get('fng_score')} · breedte {sent.get('breadth_pct')}%{extra}]".strip()
        )
        self._say(msg)
        self.notify("buy", market, f"KOOP {market}", f"{msg} — stop rond {stop:.4f}", cooldown_sec=60)
        return True

    @staticmethod
    def _eff_rsi_exit(p, sent):
        return min(90.0, max(66.0, _fin(p.get("rsi_exit"), 77.0) + _fin((sent or {}).get("rsi_exit_shift"), 0.0)))

    def attach_friday_desk(self, desk):
        """Koppelt een FridayDesk-instantie bidirectioneel aan de engine."""
        self.friday_desk = desk
        return desk

    def _should_route_to_friday_proposal(self, sent=None):
        """Laat PAPER zelfstandig kopen; routeert alleen naar F.R.I.D.A.Y.-voorstel als de limiet bijna bereikt is."""
        if getattr(self, "mode", "paper") != "live":
            open_cnt = len(self.open_trades())
            return open_cnt >= self.max_positions
        sent = sent or self.get_sentiment_context()
        fng = int(sent.get("fng_score") or 50)
        breadth = float(sent.get("breadth_pct") or 0.0)
        open_cnt = len(self.open_trades())
        return (fng <= 20) or (breadth < 25.0) or (open_cnt >= max(1, self.max_positions - 1))

    def _submit_friday_proposal_if_available(self, market, side="buy", regime="AUTO_SETUP", rationale="", notional_eur=None):
        desk = getattr(self, "friday_desk", None)
        if desk is None or not hasattr(desk, "queue_trade_proposal"):
            return False

        try:
            res = desk.queue_trade_proposal(
                market=market,
                side=side,
                notional_eur=notional_eur,
                regime=regime,
                rationale=rationale,
                skip_if_exists=True,
            )
            st = res.get("status")
            if st == "pending":
                self._say(f"F.R.I.D.A.Y. voorstel #{res.get('proposal_id')} geplaatst voor {market} ({regime}) — wacht op goedkeuring")
                return True
            if st == "vetoed":
                reasons = ", ".join((res.get("risk") or {}).get("reasons") or [])
                self._say(f"RiskGuard veto op {market}: {reasons}")
                return True
        except Exception as e:
            self._say(f"F.R.I.D.A.Y. voorstel mislukt voor {market}: {e}")
        return False

    def _entry_block_reason(self, market, rsi_v, p, sent):
        """Gedeelde instap-filters voor scan- en F1-instappen (voorkomt koop/verkoop-churn)."""
        if not self.allow_stablecoins and is_stablecoin(market):
            return "Stablecoin: geen handel"
        last_exit = self._coin_exit_times.get(market, 0.0)
        if last_exit > 0 and self.reentry_cooldown_sec:
            elapsed = time.time() - last_exit
            if elapsed < self.reentry_cooldown_sec:
                rem_min = max(1, int(math.ceil((self.reentry_cooldown_sec - elapsed) / 60.0)))
                return f"Herinstap-rust ({rem_min}m resterend)"

        cap = self._eff_rsi_exit(p, sent) - 5.0
        if rsi_v is not None and _fin(rsi_v, 0.0) >= cap:
            return f"RSI {_fin(rsi_v, 0.0):.1f} te dicht bij verkoopgrens ({cap + 5.0:.0f})"
        return ""

    # ------------------------------------------------------------------ beurs-stops (punt 2)
    def _fmt_price(self, x):
        """Rondt een stopprijs AF (naar beneden) op `price_sig_digits` significante cijfers."""
        d = Decimal(repr(float(x)))
        if d <= 0:
            return "0"
        q = Decimal(1).scaleb(d.adjusted() - (self.price_sig_digits - 1))
        return format(d.quantize(q, rounding=ROUND_DOWN), "f")

    @staticmethod
    def _fmt_qty(x):
        return format(Decimal(repr(float(x))).quantize(Decimal("0.00000001"), rounding=ROUND_DOWN), "f")

    def _ex_body(self, body):
        if self.operator_id.isdigit():
            return {**body, "operatorId": int(self.operator_id)}
        return body

    def _exch_enabled(self, t=None):
        if self.mode != "live" or not self.exchange_stops or not os.getenv("BITVAVO_API_KEY"):
            return False
        return t is None or t.get("mode") == "live"

    def _ex_get_order(self, market, order_id):
        try:
            res = self._client().getOrder(market, order_id)
        except Exception as e:
            log_swallowed("exch.get_order", e)
            return None
        if isinstance(res, dict) and "error" not in res and res.get("status"):
            return res
        return None

    def _ex_place_stop(self, market, qty, stop_price):
        """Plaatst een stopLoss-marktorder (verkoop) op Bitvavo. Geeft (order_id, fout)."""
        amount = self._fmt_qty(qty)
        trigger = self._fmt_price(stop_price)
        if float(amount) <= 0 or float(trigger) <= 0:
            return None, "ongeldige hoeveelheid of stopprijs"
        body = self._ex_body({
            "amount": amount,
            "triggerType": "price",
            "triggerReference": "lastTrade",
            "triggerAmount": trigger,
        })
        try:
            res = self._client().placeOrder(market, "sell", "stopLoss", body)
        except Exception as e:
            return None, str(e)
        if not isinstance(res, dict) or "error" in res or not res.get("orderId"):
            return None, str(res.get("error") if isinstance(res, dict) else res)
        return str(res["orderId"]), None

    def _ex_cancel_or_status(self, market, order_id):
        """Annuleert een beurs-stop. Geeft (status, info): cancelled | filled | gone | unknown."""
        try:
            client = self._client()
            kw = {"operatorId": int(self.operator_id)} if self.operator_id.isdigit() else {}
            try:
                res = client.cancelOrder(market, order_id, **kw)
            except TypeError:
                res = client.cancelOrder(market, order_id)
            if isinstance(res, dict) and res.get("orderId") and "error" not in res:
                return "cancelled", None
        except Exception as e:
            log_swallowed("exch.cancel", e)
        info = self._ex_get_order(market, order_id)
        if info:
            st = str(info.get("status") or "")
            if st == "filled":
                return "filled", info
            if st.startswith("cancel") or st in ("expired", "rejected"):
                return "gone", info
        return "unknown", info

    def _set_trade_exch_stop(self, trade_id, order_id, stop_price):
        with self.lock, self._conn() as c:
            c.execute(
                "UPDATE trades SET exch_stop_id=?, exch_stop_price=? WHERE id=?",
                (order_id, stop_price if order_id else None, trade_id),
            )

    def _attach_exchange_stop(self, t, stop):
        """Plaatst de beurs-stop voor een open live-trade en bewaart het order-id."""
        if not self._exch_enabled(t) or float(stop or 0.0) <= 0:
            return False
        oid, err = self._ex_place_stop(t["market"], float(t["qty"]), stop)
        if oid:
            self._set_trade_exch_stop(t["id"], oid, float(stop))
            self._say(f"Beurs-stop geplaatst {t['market']} @ {self._fmt_price(stop)} (order {oid})")
            return True
        self._say(f"WAARSCHUWING: beurs-stop {t['market']} niet geplaatst: {err}")
        self.notify(
            "exch_stop", t["market"], f"BEURS-STOP ONTBREEKT {t['market']}",
            f"Positie draait alleen op de software-stop. Fout: {err}", cooldown_sec=600,
        )
        return False

    def _ratchet_exchange_stop(self, t, new_stop):
        """Schuift de beurs-stop mee omhoog (trailing), alleen bij een merkbare stap."""
        if not self._exch_enabled(t) or float(new_stop or 0.0) <= 0:
            return
        oid = t.get("exch_stop_id")
        cur = float(t.get("exch_stop_price") or 0.0)
        if oid and cur > 0 and float(new_stop) < cur * (1.0 + self.exch_stop_min_step_pct / 100.0):
            return
        if oid:
            st, info = self._ex_cancel_or_status(t["market"], oid)
            if st == "filled":
                self._close(t, _fin((info or {}).get("filledAmountQuote"), 0.0) / max(1e-12, _fin((info or {}).get("filledAmount"), 0.0)) or float(new_stop), "exchange_stop")
                return
            if st == "unknown":
                return  # oude stop blijft staan; volgende tick opnieuw proberen
            self._set_trade_exch_stop(t["id"], None, None)
        self._attach_exchange_stop({**t, "exch_stop_id": None}, new_stop)

    def _sync_exchange_stops(self, live_px):
        """Elke ~10s: zet ontbrekende beurs-stops, verwerk gevulde stops en vervang weggevallen stops."""
        if not self._exch_enabled():
            return
        now = time.time()
        if now - self._exch_stop_last_sync < self.exch_stop_sync_sec:
            return
        self._exch_stop_last_sync = now
        for t in self.open_trades():
            if t.get("mode") != "live":
                continue
            mk = t["market"]
            oid = t.get("exch_stop_id")
            px = _fin(live_px.get(mk), 0.0)
            if not oid:
                stop = _fin(t.get("stop_price") or t.get("stop"), 0.0)
                if stop > 0 and px > stop * 1.002:
                    self._attach_exchange_stop(t, stop)
                continue
            info = self._ex_get_order(mk, oid)
            if not info:
                continue
            st = str(info.get("status") or "")
            if st == "filled":
                self._close(t, px or _fin(t.get("entry_price"), 0.0), "exchange_stop")
            elif st.startswith("cancel") or st in ("expired", "rejected"):
                self._say(f"Beurs-stop {mk} is '{st}'; wordt opnieuw geplaatst")
                self._set_trade_exch_stop(t["id"], None, None)

    def _close(self, t, price, reason):
        with self.lock:
            with self._conn() as c:
                fresh_row = c.execute("SELECT * FROM trades WHERE id=? AND status='open'", (t["id"],)).fetchone()
            if not fresh_row:
                return
            t = dict(fresh_row)
            qty = float(t["qty"])
            exit_px = price
            proceeds = qty * price * (1.0 - FEE)
            if t["mode"] == "live":
                base = t["market"].split("-")[0]
                amount = qty
                had_stop = bool(t.get("exch_stop_id"))
                exch_fill = None
                if had_stop:
                    st, info = self._ex_cancel_or_status(t["market"], t["exch_stop_id"])
                    if st == "filled":
                        exch_fill = info
                    elif st == "unknown":
                        self._say(f"Beurs-stop {t['market']}: status onbekend, verkoop uitgesteld")
                        return
                if exch_fill is not None:
                    # De beurs-stop is al uitgevoerd: boek die fill, verkoop niets opnieuw.
                    fi = self._fill_info(exch_fill, t["market"])
                    if fi and fi["price"] > 0:
                        exit_px, proceeds = fi["price"], fi["received"]
                    else:
                        proceeds = qty * price * (1.0 - FEE)
                    reason = "exchange_stop"
                else:
                    tries = 3 if had_stop else 1
                    for k in range(tries):
                        try:
                            bal = self._client().balance({"symbol": base})
                            if isinstance(bal, list) and bal:
                                avail = float(bal[0].get("available", 0) or 0)
                                if avail >= qty * 0.999 or k == tries - 1:
                                    if avail < amount:
                                        amount = avail
                                    break
                                time.sleep(0.3)  # saldo van de geannuleerde stop komt nog vrij
                            else:
                                break
                        except Exception as e:
                            log_swallowed("close.balance", e)
                            break
                    if amount <= 0:
                        self._say(f"Live verkoop {t['market']} overgeslagen: geen beschikbaar saldo")
                        return
                    try:
                        res = self._client().placeOrder(t["market"], "sell", "market", self._ex_body({"amount": self._fmt_qty(amount)}))
                    except Exception as e:
                        self._say(f"Live verkoop fout {t['market']}: {e}")
                        return
                    if not isinstance(res, dict) or "error" in res:
                        self._say(f"Live verkoop fout {t['market']}: {res.get('error') if isinstance(res, dict) else res}")
                        return
                    fi = self._fill_info(res, t["market"])
                    if fi and fi["price"] > 0:
                        exit_px, proceeds = fi["price"], fi["received"]
                    else:
                        proceeds = amount * price * (1.0 - FEE)
            pnl = proceeds - self._trade_cost(t)

            def _commit_close(c):
                cur_row = c.execute("SELECT value FROM state WHERE key='cash'").fetchone()
                cur_cash = float(cur_row["value"]) if cur_row and cur_row["value"] is not None else float(self.start_capital)
                new_cash = round(cur_cash + proceeds, 8)
                upd = c.execute(
                    "UPDATE trades SET status='closed',exit_price=?,pnl_eur=?,closed_at=?,reason=? WHERE id=? AND status='open'",
                    (exit_px, pnl, now_iso(), reason, t["id"]),
                )
                if upd.rowcount == 1:
                    c.execute("INSERT OR REPLACE INTO state VALUES('cash',?)", (str(new_cash),))
                return upd.rowcount == 1

            if not self._exec_write(_commit_close):
                return

            self._coin_exit_times[t["market"]] = time.time()
            if self.funnel_tracker is not None:
                role_tag = str(t.get("regime") or "BOLLINGER_DIP")
                if role_tag in ("NEWS_SCOUT", "RS_TREND", "BOLLINGER_DIP"):
                    self.funnel_tracker.record_close(role_tag, pnl)
            if reason in ("stop", "trailing_stop", "exchange_stop") and pnl < 0:
                self._coin_stop_times[t["market"]] = time.time()
                self._set("coin_stop_times", json.dumps(self._coin_stop_times))
            self.alerts = [a for a in self.alerts if a.get("market") != t["market"]]
        msg = f"VERKOOP {t['market']} @ {exit_px:.4f} P&L €{pnl:+.2f} ({reason})"
        self._say(msg)
        self.notify("sell", t["market"], f"VERKOCHT {t['market']}", msg, cooldown_sec=60)
        self._maybe_auto_ai(trigger="trades")

    def _check_sell_now_advice(self, t, s, stop, eff_rsi_exit, p):
        price = float(s["price"])
        entry = float(t["entry_price"])
        pnl_eur = price * (1.0 - FEE) * float(t["qty"]) - self._trade_cost(t)
        reasons = []
        if stop > 0 and price <= stop * 1.004:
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

    # ------------------------------------------------------------------ automatische leerprocessen
    def _maybe_auto_ai(self, trigger="periodic"):
        if not os.getenv("GEMINI_API_KEY"):
            return
        try:
            with self._conn() as c:
                closed_cnt = c.execute("SELECT COUNT(*) AS n FROM trades WHERE status='closed'").fetchone()["n"]
                cand_cnt = c.execute("SELECT COUNT(*) AS n FROM strategies WHERE status='candidate'").fetchone()["n"]
            if cand_cnt >= self.max_candidates - 2:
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
        except Exception as e:
            log_swallowed("auto_ai.schedule", e)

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
                    target=self._safe_factory,
                    kwargs={"iterations": self.auto_factory_iterations},
                    daemon=True,
                ).start()
        except Exception as e:
            log_swallowed("auto_factory.schedule", e)

    def _maybe_auto_evolve(self):
        if not self.auto_evolve_enabled or self.evolver is None:
            return
        with self.lock:
            if self._evolve_running or self._factory_running:
                return
        try:
            now = time.time()
            last = float(self._get("last_evolve_ts", "0") or 0)
            if last <= 0:
                # eerste run 15 min na opstart, zodat hij niet samenvalt met de Idea Factory
                self._set("last_evolve_ts", now - self.auto_evolve_interval_sec + 900.0)
                return
            if (now - last) >= self.auto_evolve_interval_sec:
                self._set("last_evolve_ts", now)
                threading.Thread(target=self._safe_evolve, daemon=True).start()
        except Exception as e:
            log_swallowed("auto_evolve.schedule", e)

    def _safe_evolve(self, **kwargs):
        try:
            self.run_evolution(**kwargs)
        except Exception as e:
            self._say(f"Evolution Lab mislukt: {e} | {traceback.format_exc().splitlines()[-3:]}")

    @property
    def is_evolving(self):
        return bool(self._evolve_running)

    def start_background_evolution(self, **kwargs):
        """Start een evolutieronde op de achtergrond (voor de API). False = draait al of niet beschikbaar."""
        if self.evolver is None:
            return False
        with self.lock:
            if self._evolve_running:
                return False
        threading.Thread(target=self._safe_evolve, kwargs=kwargs, daemon=True).start()
        return True

    def run_evolution(self, **kwargs):
        """Draait één evolutieronde (strategieën + toernooi-bots). Handmatig of via de scheduler."""
        if self.evolver is None:
            raise RuntimeError("evolution.py niet gevonden naast app.py")
        with self.lock:
            if self._evolve_running:
                return {"ok": False, "reason": "Evolution Lab draait al"}
            self._evolve_running = True
        try:
            return self.evolver.run(**kwargs)
        finally:
            with self.lock:
                self._evolve_running = False

    def get_evolution_state(self):
        if self.evolver is None:
            return {"enabled": False}
        try:
            st = self.evolver.get_state()
            st["running"] = bool(self._evolve_running)
            st["auto"] = bool(self.auto_evolve_enabled)
            return st
        except Exception as e:
            log_swallowed("evolution.state", e)
            return {"enabled": True, "error": str(e)}

    def _safe_factory(self, iterations):
        try:
            self.run_idea_factory(iterations=iterations, promote_best=True)
        except Exception as e:
            self._say(f"Automatische Idea Factory mislukt: {e}")

    def _safe_propose_ai(self):
        try:
            self.propose_ai_improvement(batch_count=self.auto_ai_batch_count)
        except Exception as e:
            self._say(f"Automatisch AI-voorstel mislukt: {e}")

    def _safe_ensure_v2(self):
        try:
            self.ensure_v2_candidate()
        except Exception as e:
            self._say(f"V2-kandidaat aanmaken mislukt: {e}")

    # ------------------------------------------------------------------ handmatig
    def manual_buy(self, market):
        m = str(market).upper().strip()
        if not m.endswith("-EUR") or m in self.excluded or "SHIB" in m:
            raise ValueError(f"Markt {m} is uitgesloten of ongeldig")
        if not self.allow_stablecoins and is_stablecoin(m):
            raise ValueError(f"{m} is een stablecoin; zet ALLOW_STABLECOINS=true om hierin te handelen")
        with self.lock:
            open_list = self.open_trades()
            open_m = {t["market"] for t in open_list}
            if m in open_m:
                raise ValueError(f"Er is al een open positie voor {m}")
            if len(open_list) >= self.max_positions:
                raise ValueError(f"Maximum van {self.max_positions} open posities bereikt")
            if self._get("halted") == "1":
                raise ValueError("Daglimiet bereikt; handel is gepauzeerd")
            version, p = self.active_strategy()
            df = add_v2_indicators(self.candles(m, 100, "15m"))
            if df.empty:
                raise ValueError(f"Geen marktdata beschikbaar voor {m}")
            last = df.iloc[-1]
            price = _fin(last.close, 0.0)
            if price <= 0:
                raise ValueError(f"Ongeldige koers voor {m}")
            atr_v = _fin(last.atr, price * 0.01)
            if atr_v <= 0:
                atr_v = price * 0.01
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
            tick_fresh = (time.time() - self._last_tick_ts) <= 15.0
            if sig_price and tick_fresh:
                price = float(sig_price)
            else:
                try:
                    raw = self._http(f"{API}/ticker/price?market={m}", retries=0, timeout=4, essential=True)
                except Exception as e:
                    raise ValueError(f"Geen actuele koers beschikbaar voor {m}: {e}")
                price = _fin((raw or {}).get("price") if isinstance(raw, dict) else None, 0.0)
                if price <= 0:
                    raise ValueError(f"Geen actuele koers beschikbaar voor {m}")
            self._close(target, price, "manual_sell")
            return {"market": m, "price": price}

    # ------------------------------------------------------------------ analyse
    def _analyze_legacy(self, m, p):
        df = add_indicators(self.candles(m, 100, "15m"), p)
        if df.empty:
            raise ValueError(f"Geen candles voor {m}")
        last = df.iloc[-1]
        price = _fin(last.close, 0.0)
        ema_f = _fin(last.ema_f, 0.0)
        ema_s = _fin(last.ema_s, 0.0)
        rsi_v = _fin(last.rsi, 50.0)
        atr_v = _fin(last.atr, price * 0.01)
        bull = bool(ema_f > ema_s and p["rsi_min"] <= rsi_v <= p["rsi_max"])
        return {
            "price": price,
            "rsi": round(rsi_v, 1),
            "atr": round(atr_v, 4),
            "reason": "EMA bull + RSI OK" if bull else "Geen EMA/RSI setup",
            "signal": "KOOP" if bull else "WACHT",
            "_atr": atr_v,
            "_entry": bull,
            "_bear": bool(ema_f < ema_s),
        }

    def _btc_context(self):
        df = self.candles("BTC-EUR", 60, "15m")
        if len(df) < 6:
            return "", None
        if len(df) >= 51:
            c50 = _fin(df["close"].iloc[-50], 0.0)
            if c50 > 0:
                self._btc_roc48 = (_fin(df["close"].iloc[-2], c50) / c50 - 1.0) * 100.0
        c_now = _fin(df["close"].iloc[-2], 0.0)
        c_prev = _fin(df["close"].iloc[-6], 0.0)
        breaker = ""
        if c_now > 0 and c_prev > 0:
            drop = (c_now / c_prev - 1) * 100
            if drop < -1.5:
                breaker = f"BTC {drop:.1f}% in 1 uur"
        btc_ret = np.log((df["close"] / df["close"].shift(1)).replace(0, np.nan)).iloc[-25:-1]
        return breaker, btc_ret

    def _analyze_v2(self, m, p, btc_breaker, breadth_pct=None, fng_score=None, btc_ret=None):
        d15 = add_v2_indicators(self.candles(m, 100, "15m"))
        if len(d15) < 2:
            raise ValueError(f"Te weinig 15m-candles voor {m}")
        h4 = self._cached_4h_row(m)
        c = d15.iloc[-2]
        price = _fin(d15.iloc[-1].close, 0.0)
        if price <= 0:
            raise ValueError(f"Ongeldige laatste koers voor {m}")
        close_v = _fin(c.close, price)
        ema20_v = _fin(c.ema20, close_v)
        rsi_v = _fin(c.rsi, 50.0)
        adx_v = _fin(c.adx, 0.0)
        atr_v = _fin(c.atr, price * 0.01)
        if atr_v <= 0:
            atr_v = price * 0.01
        atr_pct_v = _fin(c.atr_pct, 0.0)
        atr_avg_v = _fin(c.atr_avg, 0.0)
        sigma_pct_v = _fin(getattr(c, "sigma_pct", None), atr_pct_v)
        vol_v = _fin(c.volume, 0.0)
        vsma_v = _fin(c.vsma, 0.0)
        bbl_v = _fin(c.bbl, close_v)
        bbm_v = _fin(c.bbm, close_v)

        # Schat beta t.o.v. BTC over minimaal 96 gesloten 15m-bars (met fallback als kortere reeks beschikbaar is)
        beta_btc = 1.0 if m == "BTC-EUR" else 1.25
        if m != "BTC-EUR" and btc_ret is not None and len(d15) >= 20:
            win_bars = min(len(d15) - 1, 100)
            coin_ret = np.log((d15["close"] / d15["close"].shift(1)).replace(0, np.nan)).iloc[-win_bars:-1]
            btc_slice = btc_ret.iloc[-win_bars:] if len(btc_ret) >= win_bars else btc_ret
            n_common = min(len(coin_ret), len(btc_slice))
            min_obs = 48 if n_common >= 60 else 12
            if n_common >= min_obs:
                x = np.asarray(btc_slice.iloc[-n_common:], dtype=float)
                y = np.asarray(coin_ret.iloc[-n_common:], dtype=float)
                mask = np.isfinite(x) & np.isfinite(y)
                if mask.sum() >= min_obs:
                    var_m = float(np.var(x[mask], ddof=1))
                    if var_m > 1e-12:
                        cov_im = float(np.cov(y[mask], x[mask], ddof=1)[0, 1])
                        raw_beta = cov_im / var_m
                        # Licht krimpen richting 1.15 bij kleinere steekproef (<96 obs) voor stabiliteit
                        shrink = min(1.0, float(mask.sum()) / 96.0)
                        adj_beta = shrink * raw_beta + (1.0 - shrink) * 1.15
                        beta_btc = round(max(0.2, min(2.5, adj_beta)), 2)

        breaker = btc_breaker or (
            f"ATR% {atr_pct_v:.2f} > 2.5x gemiddelde"
            if (atr_avg_v > 0 and atr_pct_v > 2.5 * atr_avg_v)
            else ""
        )
        ema50_15m = _fin(c.ema50, ema20_v)
        fast_up = bool(price > ema50_15m and price > ema20_v)
        up = bool(fast_up or h4["trend_4h"])
        prev_c = _fin(d15["close"].iloc[-6], close_v) if len(d15) >= 6 else close_v
        mom_1h_pct = ((price / prev_c - 1.0) * 100.0) if prev_c > 0 else 0.0
        regime, reason, ok = classify(
            adx_v, up, breaker, close_v, ema20_v, rsi_v, vol_v, vsma_v, bbl_v, p,
            breadth_pct=breadth_pct, mom_pct=mom_1h_pct, price_above_ema20=(price > ema20_v),
            fng_score=fng_score, live_price=price
        )
        # Signaalmodules: dezelfde stemming als in de simulator
        roc48_v = _fin(getattr(c, "roc48", None), 0.0)
        mv = (
            _fin(getattr(c, "hh24", None), 1e18), _fin(getattr(c, "hh72", None), 1e18), roc48_v,
            (roc48_v - float(self._btc_roc48)) if m != "BTC-EUR" else 0.0,
            _fin(getattr(c, "bbw_r1", None), 99.0), _fin(getattr(c, "bbu", None), 1e18),
            _fin(getattr(c, "rsi_fast", None), 50.0), _fin(getattr(c, "ibs", None), 0.5),
        )
        via_module = False
        if sigmod.uses_modules(p):
            r_m, ok_m, tag_m = sigmod.vote_entry(
                p, regime, ok, close_v, adx_v, rsi_v, (vol_v / vsma_v) if vsma_v > 0 else 0.0,
                bbm_v, ema20_v, mv, up, bool(breaker),
            )
            if ok_m:
                regime, ok = r_m, True
                via_module = tag_m != "klassiek"
                if via_module:
                    reason = f"Signaalmodule {tag_m}"
            elif ok:
                ok = False
                reason = "Onvoldoende overeenstemming tussen signalen"
        bbu_v = _fin(c.bbu, close_v)
        zscore_v = _fin(getattr(c, "zscore", None), 0.0)
        ibs_v = _fin(getattr(c, "ibs", None), 0.5)
        rsi_fast_v = _fin(getattr(c, "rsi_fast", None), rsi_v)
        rsi_norm_v = _fin(getattr(c, "rsi_norm", None), 0.5)
        prev_high_v = _fin(getattr(c, "prev_high", None), 0.0)
        vol_spike_v = bool(getattr(c, "vol_spike", False))
        bb_span = bbu_v - bbl_v
        bb_pos_pct = max(0.0, min(1.0, (price - bbl_v) / bb_span)) if bb_span > 0 else 0.5
        vol_ratio_v = round(vol_v / vsma_v, 2) if vsma_v > 0 else 0.0
        upside_to_mid = ((bbm_v - price) / price * 100.0) if price > 0 else 0.0
        upside_to_upper = ((bbu_v - price) / price * 100.0) if price > 0 else 0.0
        expected_upside_pct = max(0.0, upside_to_upper)

        regime_bars, regime_transition = _regime_run_info(d15, p, breadth_pct=breadth_pct)
        if ok and not via_module and regime == "TREND" and regime_bars <= 1 and vol_ratio_v < max(1.25, float(p["vol_mult_trend"])):
            ok = False
            reason = f"Verse TREND-overgang ({regime_transition}) wacht op extra volume"
        elif ok and not via_module and regime in ("RANGE", "REBOUND") and regime_bars >= 16 and ibs_v > 0.45 and rsi_fast_v > 30.0:
            ok = False
            reason = f"Langdurige RANGE ({regime_bars}b): wacht op diepere IBS/RSI2-dip"

        win_prob = estimate_setup_probability(
            regime=regime,
            adx_v=adx_v,
            rsi_v=rsi_v,
            rsi_norm_v=rsi_norm_v,
            ibs_v=ibs_v,
            vol_ratio_v=vol_ratio_v,
            uptrend=up,
            breadth_pct=breadth_pct,
            fng_score=fng_score,
            regime_bars=regime_bars,
        )

        return {
            "price": price,
            "ema20": round(ema20_v, 6),
            "rsi": round(rsi_v, 1),
            "rsi_fast": round(rsi_fast_v, 1),
            "rsi_norm": round(rsi_norm_v, 2),
            "ibs": round(ibs_v, 2),
            "adx": round(adx_v, 1),
            "atr": round(atr_v, 4),
            "atr_pct": round(atr_pct_v, 2),
            "sigma_pct": round(sigma_pct_v, 2),
            "beta_btc": beta_btc,
            "vol_ratio": vol_ratio_v if vsma_v > 0 else None,
            "trend_4h": up,
            "ema50_4h": h4["ema50_4h"],
            "ema200_4h": h4["ema200_4h"],
            "regime": regime,
            "regime_bars": regime_bars,
            "regime_transition": regime_transition,
            "win_prob": win_prob,
            "reason": reason,
            "signal": "KOOP" if ok else ("PAUSE" if regime == "PAUSE" else "WACHT"),
            "bbm": round(bbm_v, 6),
            "zscore": round(zscore_v, 2),
            "_atr": atr_v,
            "_entry": ok,
            "_bbm": bbm_v,
            "_prev_high": prev_high_v,
            "_vol_spike": vol_spike_v,
            "_mom_1h_pct": mom_1h_pct,
            "_bb_pos_pct": bb_pos_pct,
            "_mid_upside_pct": upside_to_mid,
            "_expected_upside_pct": expected_upside_pct,
            "_mv": mv,
            "_up": bool(up),
            "_breaker": bool(breaker),
            "_via_module": via_module,
        }

    def _manage_v2(self, t, s, p, sent=None):
        sent = sent or self.get_sentiment_context()
        e = _fin(t.get("entry_price"), 0.0)
        price = _fin(s.get("price"), 0.0)
        if e <= 0 or price <= 0:
            return
        atr_v = _fin(s.get("atr"), e * 0.01)
        if atr_v <= 0:
            atr_v = e * 0.01
        rsi_v = _fin(s.get("rsi"), 50.0)
        bbm_v = _fin(s.get("_bbm"), _fin(s.get("bbm"), 0.0))
        prev_high_v = _fin(s.get("_prev_high"), 0.0)
        tick_pct = _fin(s.get("tick_pct"), 0.0)
        expected_upside_v = _fin(s.get("_expected_upside_pct"), 2.0)

        opened_raw = t.get("opened_at")
        age_hours = 0.0
        if opened_raw:
            try:
                opened_dt = datetime.fromisoformat(str(opened_raw).replace("Z", "+00:00"))
                if opened_dt.tzinfo is None:
                    opened_dt = opened_dt.replace(tzinfo=timezone.utc)
                age_hours = max(0.0, (datetime.now(timezone.utc) - opened_dt).total_seconds() / 3600.0)
            except Exception:
                age_hours = 0.0
        bars_held = int(age_hours * 4.0)
        max_n_candles = int(float(p.get("max_hold_bars", self.max_hold_hours * 4.0)))

        low_px = _fin(s.get("low"), price)
        high_px = _fin(s.get("high"), price)
        if low_px <= 0 or low_px > price:
            low_px = price
        if high_px <= 0 or high_px < price:
            high_px = price

        hi, stop, exit_reason, eff_rsi_exit = _v2_evaluate_position_step(
            entry=e,
            high_seen=_fin(t.get("highest_price"), e),
            stop=_fin(t.get("stop_price") or t.get("stop"), 0.0),
            price=price,
            low_px=low_px,
            high_px=high_px,
            atr_v=atr_v,
            rsi_v=rsi_v,
            bbm_v=bbm_v,
            prev_high_v=prev_high_v,
            regime=t.get("regime"),
            bars_held=bars_held,
            p=p,
            fng_score=int(sent.get("fng_score", 50) or 50),
            breadth_pct=_fin(sent.get("breadth_pct"), 50.0),
            trail_mult=_fin(sent.get("trail_mult"), 1.0),
            rsi_exit_shift=_fin(sent.get("rsi_exit_shift"), 0.0),
            tick_pct=tick_pct,
            expected_upside_pct=expected_upside_v,
            max_hold_bars=max_n_candles,
        )
        with self.lock, self._conn() as c:
            c.execute("UPDATE trades SET highest_price=?, stop_price=? WHERE id=?", (hi, stop, t["id"]))

        if exit_reason is not None:
            self._close(t, price, exit_reason)
        else:
            self._ratchet_exchange_stop(t, stop)
            self._check_sell_now_advice(t, s, stop, eff_rsi_exit, p)

    def _analyze_one(self, m, p, breaker, v2, breadth_pct=None, fng_score=None, btc_ret=None):
        return (
            self._analyze_v2(m, p, breaker, breadth_pct=breadth_pct, fng_score=fng_score, btc_ret=btc_ret)
            if v2
            else self._analyze_legacy(m, p)
        )

    def _closed_loop_learning_locked(self):
        """Leert direct van recente gesloten trades per munt en per regime."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT market, regime, pnl_eur, reason FROM trades WHERE status='closed' ORDER BY id DESC LIMIT 100"
            ).fetchall()
        coin_stats = {}
        regime_stats = {}
        for r in rows:
            mk = r["market"] or ""
            rg = r["regime"] or "ONBEKEND"
            pnl = float(r["pnl_eur"] or 0.0)
            cs = coin_stats.setdefault(mk, {"pnl": 0.0, "trades": 0, "wins": 0, "stops": 0})
            cs["pnl"] += pnl
            cs["trades"] += 1
            if pnl > 0:
                cs["wins"] += 1
            if (r["reason"] or "") == "stop":
                cs["stops"] += 1

            rs = regime_stats.setdefault(rg, {"pnl": 0.0, "trades": 0, "wins": 0})
            rs["pnl"] += pnl
            rs["trades"] += 1
            if pnl > 0:
                rs["wins"] += 1
        return coin_stats, regime_stats

    def _heavy_loss_coins_locked(self):
        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.loss_pressure_days)).isoformat(timespec="seconds")
        threshold = -max(0.15, self.start_capital * self.loss_pressure_pct / 100.0)
        with self._conn() as c:
            rows = c.execute(
                "SELECT market, SUM(pnl_eur) AS tot_pnl, COUNT(*) AS cnt "
                "FROM trades WHERE status='closed' AND closed_at >= ? GROUP BY market",
                (cutoff,),
            ).fetchall()
        return {
            r["market"]: float(r["tot_pnl"] or 0.0)
            for r in rows
            if float(r["tot_pnl"] or 0.0) <= threshold and int(r["cnt"] or 0) >= 1
        }
        
    def _coin_brake_blocked(self, market, cs, heavy_loss_coins, sig=None):
        sig = sig or {}
        spread_pct = float(sig.get("spread_pct") or 0.0)
        if spread_pct > self.max_spread_pct:
            return True, f"spread {spread_pct:.2f}%"
        if market in self.watch_risk_coins and float(cs.get("pnl", 0.0)) < 0:
            return True, "watch_risk_coins"
        if market in heavy_loss_coins:
            return True, "heavy_loss_rolling"
        if int(cs.get("trades", 0)) >= 2 and float(cs.get("pnl", 0.0)) <= -0.50:
            return True, "rolling_pnl"
        return False, ""

    # ------------------------------------------------------------------ afwijkingsmonitor
    def _check_degradation_locked(self):
        if self._get("entries_paused") == "1" or self._get("recon_blocked") == "1":
            return True
        base_id = int(self._get("degrade_after_id", "0") or 0)
        with self._conn() as c:
            rows = c.execute(
                "SELECT pnl_eur FROM trades WHERE status='closed' AND id > ? ORDER BY id DESC LIMIT ?",
                (base_id, self.degrade_n),
            ).fetchall()
        if len(rows) < self.degrade_n:
            return False
        pct = sum(float(r["pnl_eur"] or 0.0) for r in rows) / self.start_capital * 100.0
        if pct <= -self.degrade_pct:
            self._set("entries_paused", "1")
            msg = f"Laatste {self.degrade_n} trades samen {pct:+.2f}% van kapitaal: nieuwe instappen gepauzeerd"
            self._say(f"AFWIJKING: {msg}")
            self.notify("degrade", "SYSTEM", "STRATEGIE-AFWIJKING", msg, cooldown_sec=3600)
            return True

    def _mark_degrade_baseline(self):
        with self._conn() as c:
            r = c.execute("SELECT COALESCE(MAX(id),0) AS m FROM trades").fetchone()
        self._set("degrade_after_id", int(r["m"]))

    def resume_entries(self):
        self._mark_degrade_baseline()
        self._set("entries_paused", "0")
        self._set("recon_blocked", "0")
        self._set("recon_blocked_reason", "")
        self._recon_bad_since = 0.0
        self._say("Nieuwe instappen hervat (handmatig)")
        return {"entries_paused": False}

    def _fast_tick_once(self):
        """Formule 1 pit-crew tick: actuele koersen, stops, exits en gefilterde momentum-reactie op seconden."""
        try:
            t_raw = self._http(f"{API}/ticker/price", retries=0, timeout=2.5, essential=True)
        except Exception:
            return
        if not isinstance(t_raw, list):
            return
        live_px = {}
        for item in t_raw:
            mk = str(item.get("market", "")).upper()
            px = _fin(item.get("price"), 0.0)
            if mk.endswith("-EUR") and px > 0 and mk not in self.excluded and "SHIB" not in mk:
                live_px[mk] = px
        if not live_px:
            return
        now = time.time()
        fresh = (now - self._last_tick_ts) <= max(5.0, 3 * self.fast_tick_sec)
        self._last_tick_ts = now

        with self.lock:
            version, p = self.active_strategy()
            v2 = is_v2(p)
            sent = self.get_sentiment_context()
            for mk, px in live_px.items():
                sig = self.last_signals.get(mk)
                if isinstance(sig, dict):
                    prev_px = _fin(sig.get("price"), px)
                    sig["price"] = px
                    if prev_px > 0 and fresh:
                        sig["tick_pct"] = round((px / prev_px - 1.0) * 100.0, 3)
                    else:
                        sig["tick_pct"] = 0.0

            eq = self.equity(live_px)
            day_eq = self._sync_day_equity(eq)
            dd = (eq - day_eq) / day_eq * 100 if day_eq else 0.0
            if dd <= -self.max_daily_loss and self._get("halted") != "1":
                self._set("halted", "1")
                for t in self.open_trades():
                    if t["market"] in live_px:
                        self._close(t, live_px[t["market"]], "daily_hard_stop")
                self._say(f"PIT-STOP HARD STOP: dagverlies {dd:.2f}%")
                return

            try:
                self._sync_exchange_stops(live_px)
            except Exception as e:
                log_swallowed("tick.exchange_stops", e)

            if self._get("halted") == "1":
                return

            for t in self.open_trades():
                mk = t["market"]
                px = live_px.get(mk)
                if not px or px <= 0:
                    continue
                sig = self.last_signals.get(mk) or {}
                merged = {
                    **sig,
                    "price": px,
                    "atr": _fin(sig.get("atr"), float(t["entry_price"]) * 0.01),
                    "rsi": _fin(sig.get("rsi"), 50.0),
                    "_bbm": _fin(sig.get("bbm"), 0.0),
                }
                if v2:
                    self._manage_v2(t, merged, p, sent=sent)
            elif (
                    should_trigger_hard_stop(
                        px,
                        _fin(t.get("stop_price") or t.get("stop"), 0.0),
                        candle_low=_fin(merged.get("low"), px),
                        prev_close=_fin(merged.get("prev_close"), px),
                        confirm_with_prev_close=True,
                    )[0]
                    if _HAS_QUANT_SUITE
                    else px <= _fin(t.get("stop_price") or t.get("stop"), 0.0)
            ):
                stop_ref = _fin(t.get("stop_price") or t.get("stop"), 0.0)
                entry_ref = _fin(t.get("entry_price"), px)
                noise_pad = 0.996 if (entry_ref > 0 and px >= entry_ref * 0.995) else 1.0
                if stop_ref <= 0 or px <= stop_ref * noise_pad:
                    self._close(t, px, "stop")

            if self.auto_trade and not self._check_degradation_locked():
                open_list = self.open_trades()
                open_m = {t["market"] for t in open_list}
                open_cnt = len(open_list)
                now_ts = time.time()
                coin_stats, regime_stats = self._closed_loop_learning_locked()
                heavy_loss_coins = self._heavy_loss_coins_locked()
                f1_reg = regime_stats.get("F1_TICK", {"pnl": 0.0, "trades": 0})
                if (
                    int(sent.get("fng_score") or 50) <= 25
                    or float(sent.get("breadth_pct") or 0.0) < 35.0
                    or (f1_reg["trades"] >= 4 and f1_reg["pnl"] <= -0.5)
                ):
                    return
                min_tick_req = 2.40 if (f1_reg["trades"] >= 2 and f1_reg["pnl"] < 0.0) else 2.00

                ranked_ticks = sorted(
                    live_px.items(),
                    key=lambda kv: (
                        coin_stats.get(kv[0], {}).get("pnl", 0.0),
                        _fin((self.last_signals.get(kv[0]) or {}).get("win_prob"), 50.0),
                        _fin((self.last_signals.get(kv[0]) or {}).get("tick_pct"), 0.0),
                    ),
                    reverse=True,
                )
                for mk, px in ranked_ticks:
                    if open_cnt >= self.max_positions:
                        break
                    if mk in open_m or mk in self.excluded:
                        continue
                    if (now_ts - self._coin_stop_times.get(mk, 0.0)) < self.coin_stop_cooldown_sec:
                        continue
                    cs = coin_stats.get(mk, {"pnl": 0.0, "stops": 0, "wins": 0})
                    sig_chk = self.last_signals.get(mk) or {}
                    blocked, _reason = self._coin_brake_blocked(mk, cs, heavy_loss_coins, sig_chk)
                    if blocked or cs.get("stops", 0) >= 1:
                        continue
                    tick_pct_chk = _fin(sig_chk.get("tick_pct"), 0.0)
                    if tick_pct_chk >= 3.8:
                        continue
                    sig = self.last_signals.get(mk)
                    if not isinstance(sig, dict):
                        continue
                    if sig.get("news_flag") == "NIEUWS-RISICO" or not sig.get("trend_4h"):
                        continue
                    if _fin(sig.get("win_prob"), 50.0) < 55.0:
                        continue
                    ema20_ref = _fin(sig.get("ema20"), 0.0)
                    if ema20_ref > 0 and px <= ema20_ref:
                        continue
                    if self._entry_block_reason(mk, sig.get("rsi"), p, sent):
                        continue
                    tick_pct = _fin(sig.get("tick_pct"), 0.0)
                    rsi_v = _fin(sig.get("rsi"), 50.0)
                    adx_v = _fin(sig.get("adx"), 0.0)
                    vol_r = _fin(sig.get("vol_ratio"), 0.0)
                    atr_v = _fin(sig.get("atr"), px * 0.01)
                    if (
                        min_tick_req <= tick_pct <= 3.8
                        and adx_v >= 22.0
                        and 45.0 <= rsi_v <= 68.0
                        and vol_r >= 1.50
                        and sig.get("regime") == "TREND"
                    ):
                        if self._should_route_to_friday_proposal(sent):
                            self._submit_friday_proposal_if_available(
                                mk, side="buy", regime="F1_TICK",
                                rationale=f"F1 tick +{tick_pct:.2f}%, RSI {rsi_v:.1f}, ADX {adx_v:.1f}"
                            )
                        elif self._open(mk, px, atr_v, version, p, eq, regime="F1_TICK", sent=sent, news_note=f"tick +{tick_pct:.2f}%"):
                            open_m.add(mk)
                            open_cnt += 1

    # ------------------------------------------------------------------ scheduler / scan
    def start_background_scan(self, source="manual"):
        with self.lock:
            if self.is_scanning and self._scan_thread is not None and self._scan_thread.is_alive():
                return False
            self.is_scanning = True
            self.scan_progress = "Starten..."

            def _runner():
                try:
                    self.scan(source=source)
                except Exception as e:
                    self._say(f"Scan mislukt: {e} | {traceback.format_exc().splitlines()[-3:]}")
                finally:
                    with self.lock:
                        self.is_scanning = False
                        self.scan_progress = ""

            t = threading.Thread(target=_runner, name=f"scan-{source}", daemon=True)
            self._scan_thread = t
            t.start()
        return True

    def start_scheduler(self):
        with self.lock:
            if self._scheduler_started:
                return
            self._scheduler_started = True

        def _fast_loop():
            while not self._stop_event.is_set():
                if self.auto_trade:
                    self._fast_tick_once()
                self._stop_event.wait(self.fast_tick_sec)

        def _loop():
            self._say(f"F1-pitcrew actief (fast_tick={self.fast_tick_sec}s, full_scan={self.scan_interval}s, auto_trade={self.auto_trade}, mode={self.mode})")
            threading.Thread(target=self._safe_ensure_v2, daemon=True).start()
            threading.Thread(target=_fast_loop, daemon=True).start()
            while not self._stop_event.is_set():
                if self.auto_trade and RATE_GUARD.pause_left() <= 0:
                    self.start_background_scan(source="auto")
                self._maybe_auto_factory()
                self._maybe_auto_evolve()
                self._maybe_auto_ai(trigger="periodic")
                self._stop_event.wait(self.scan_interval)

        threading.Thread(target=_loop, daemon=True).start()

    def stop_scheduler(self):
        self._stop_event.set()

    def scan(self, source="manual"):
        left = RATE_GUARD.pause_left()
        if left > 0:
            self._say(f"Scan ({source}) overgeslagen: Bitvavo rate-limit pauze nog {left:.0f}s")
            return self.last_signals
        with self.lock:
            self.is_scanning = True
            self.scan_log = []
            version, p = self.active_strategy()
            prev_sent = self.get_sentiment_context()
            prev_breadth = prev_sent.get("breadth_pct")
            prev_fng = prev_sent.get("fng_score")
        v2 = is_v2(p)
        breaker, btc_ret = "", None
        if v2:
            try:
                breaker, btc_ret = self._btc_context()
            except Exception as e:
                self.scan_log.append(f"BTC-check mislukt: {e}")
            if breaker:
                self.scan_log.append(f"Circuit breaker actief: {breaker}")
        prices, live_tickers, signals = {}, {}, {}
        try:
            t_raw = self._http(f"{API}/ticker/price", retries=0, timeout=4)
            if isinstance(t_raw, list):
                for item in t_raw:
                    mk = str(item.get("market", "")).upper()
                    px = _fin(item.get("price"), 0.0)
                    if mk.endswith("-EUR") and px > 0:
                        live_tickers[mk] = px
        except Exception as e:
            log_swallowed("scan.tickers", e)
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
                    pool.submit(self._analyze_one, m, p, breaker, v2, prev_breadth, prev_fng, btc_ret): m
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
                if "price" in res and m in live_tickers:
                    res["price"] = live_tickers[m]
                    if res.get("_entry") and res.get("regime") == "TREND":
                        res["_entry"] = bool(res["price"] > 0 and res.get("rsi", 50) <= 84.0)
                signals[m] = res
                if "price" in res:
                    prices[m] = res["price"]
            with self.lock:
                self.last_signals = {m: {k: v for k, v in s.items() if not k.startswith("_")} for m, s in signals.items()}
            if done_cnt % 60 == 0 or done_cnt == total:
                self._say(f"Scan voortgang ({source}): {done_cnt}/{total} markten")
            if idx + batch_size < total and batch_size < 30:
                time.sleep(0.05)

        try:
            self.refresh_news(force=(source == "manual"))
        except Exception as e:
            log_swallowed("scan.news", e)
        if self.catalyst_scanner is not None:
            try:
                self.catalyst_scanner.refresh()
            except Exception as e:
                log_swallowed("scan.catalyst", e)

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
                if not self.allow_stablecoins and is_stablecoin(m):
                    s["news_flag"] = "STABLECOIN"
                    s["_entry"] = False
                    s["signal"] = "WACHT"
                    s["reason"] = "Stablecoin: geen handel"
                elif m in coin_risk:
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
                        s["reason"] = f"Geblokkeerd door recent verlies ({heavy_losses[m]:+.2f})"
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

            for t in self.open_trades():
                mk = t["market"]
                if mk not in prices:
                    px = live_tickers.get(mk) or _fin((self.last_signals.get(mk) or {}).get("price"), 0.0)
                    if px > 0:
                        prices[mk] = px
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
            if _HAS_EXEC_BRIDGE and sync_engine_cash_eur is not None:
                try:
                    sync_engine_cash_eur(self)
                except Exception as e:
                    log_swallowed("bridge.sync_cash", e)
            if self.mode == "live":
                try:
                    self._reconcile_state_locked(prices)
                except Exception as e:
                    log_swallowed("scan.reconcile", e)
            for t in self.open_trades():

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
            paused = self._check_degradation_locked()
            if not halted and not paused:
                open_list = self.open_trades()
                open_m = {t["market"] for t in open_list}
                open_count = len(open_list)
                coin_stats, regime_stats = self._closed_loop_learning_locked()
                trend_stats = regime_stats.get("TREND", {"pnl": 0.0, "trades": 0})
                range_heavy = sent["range_count"] >= max(6, sent["trend_count"] * 2)

                btc_1h_pct = _fin((signals.get("BTC-EUR") or {}).get("_mom_1h_pct"), 0.0)

                def _entry_rank(item):
                    mk, sig = item
                    cs = coin_stats.get(mk, {"pnl": 0.0})
                    reg_bonus = 1.0 if (sent["fng_score"] <= 25 and sig.get("regime") in ("RANGE", "REBOUND")) else 0.0
                    rs_bonus = round(_fin(sig.get("_mom_1h_pct"), 0.0) - btc_1h_pct, 2) if sent["breadth_pct"] < 35.0 else 0.0
                    return (
                        round(cs["pnl"], 2),
                        float(coin_boost.get(mk, 0.0) or 0.0),
                        reg_bonus,
                        round(_fin(sig.get("win_prob"), 50.0) / 20.0, 2),
                        rs_bonus,
                        _fin(sig.get("vol_ratio"), 0.0),
                    )

                if not breaker and self.catalyst_scanner is not None and catalyst_classify_opportunity is not None:
                    for m, s in signals.items():
                        if m in open_m or m in self.excluded or "price" not in s:
                            continue
                        if s.get("news_flag") in ("STABLECOIN", "NIEUWS-RISICO", "STOP-COOLDOWN"):
                            continue
                        if s.get("regime") == "PAUSE":
                            continue
                        raw_bb_pos = _fin(s.get("_bb_pos_pct"), 0.5)
                        safe_bb_pos = max(1e-6, raw_bb_pos)
                        news_sig = self.catalyst_scanner.score_coin(m)
                        opp = catalyst_classify_opportunity(
                            market=m,
                            price_change_1h_pct=_fin(s.get("_mom_1h_pct"), 0.0),
                            btc_change_1h_pct=btc_1h_pct,
                            vol_ratio=_fin(s.get("vol_ratio"), 0.0),
                            rsi=_fin(s.get("rsi"), 50.0),
                            bb_pos_pct=safe_bb_pos,
                            fng_score=int(sent.get("fng_score") or 50),
                            expected_upside_pct=_fin(s.get("_expected_upside_pct"), 1.0),
                            news_sig=news_sig,
                            tracker=self.funnel_tracker,
                            breadth_pct=sent.get("breadth_pct"),
                            mid_upside_pct=_fin(s.get("_mid_upside_pct"), 0.5),
                        )
                        if opp:
                            if opp["role"] in ("RS_TREND", "NEWS_SCOUT") and not s.get("trend_4h"):
                                continue
                            s["_catalyst_role"] = opp["role"]
                            s["_catalyst_upside"] = opp["net_upside_pct"]
                            s["_catalyst_news"] = opp["news_score"]
                            if not s.get("_entry") or opp["role"] == "BOLLINGER_DIP":
                                s["_entry"] = True
                                s["signal"] = "KOOP"
                                s["regime"] = opp["role"]
                                s["reason"] = opp["reason"]

                for m, s in signals.items():
                    if m in open_m or not s.get("_entry"):
                        continue
                    block = self._entry_block_reason(m, s.get("rsi"), p, sent)
                    if block:
                        if self.funnel_tracker is not None:
                            self.funnel_tracker.drop("entry_block")
                        s["_entry"] = False
                        s["signal"] = "WACHT"
                        s["reason"] = block
                max_buys_per_scan = 3
                buys_this_scan = 0

                for m, s in sorted(signals.items(), key=_entry_rank, reverse=True):
                    if open_count >= self.max_positions:
                        break
                    if buys_this_scan >= max_buys_per_scan:
                        break
                    if sent["fng_score"] <= 20 and _fin(s.get("win_prob"), 50.0) < 55.0 and float(coin_boost.get(m, 0.0) or 0.0) < 1.5:
                        s["_entry"] = False
                        s["signal"] = "WACHT"
                        s["reason"] = f"Extreme Fear poort: win_prob {s.get('win_prob', 0):.0f}% < 55%"
                        continue

                    if m in open_m or m in self.excluded or not s.get("_entry"):
                        continue
                    cs = coin_stats.get(m, {"pnl": 0.0, "stops": 0, "wins": 0})
                    if (cs["pnl"] <= -0.30 or (cs.get("stops", 0) >= 2 and cs.get("wins", 0) == 0)) and float(coin_boost.get(m, 0.0) or 0.0) < 2.5:
                        if self.funnel_tracker is not None:
                            self.funnel_tracker.drop("coin_loss_memory")
                        s["_entry"] = False
                        s["signal"] = "WACHT"
                        s["reason"] = f"Munt-geheugen pauze ({cs['pnl']:+.2f} EUR, {cs.get('stops', 0)} stops)"
                        continue
                    if (
                        s.get("regime") == "TREND"
                        and (sent["fng_score"] <= 20 or range_heavy)
                        and trend_stats["trades"] >= 10
                        and trend_stats["pnl"] < -1.5
                        and float(coin_boost.get(m, 0.0) or 0.0) < 1.5
                        and "momentum" not in str(s.get("reason", "")).lower()
                    ):
                        s["_entry"] = False
                        s["signal"] = "WACHT"
                        s["reason"] = f"TREND geremd bij F&G {sent['fng_score']} & {sent['range_count']}R/{sent['trend_count']}T"
                        continue
                    if sent["breadth_pct"] < 15.0 and s.get("regime") == "TREND" and float(coin_boost.get(m, 0.0) or 0.0) < 1.5 and "momentum" not in str(s.get("reason", "")).lower():
                        s["_entry"] = False
                        s["signal"] = "WACHT"
                        s["reason"] = "Zwakte-filter: TREND geblokkeerd bij breedte < 15%"
                        continue
                    if sent["fng_score"] >= 80 and (s.get("rsi") or 0) > (p["rsi_trend_max"] - 3):
                        s["_entry"] = False
                        s["signal"] = "WACHT"
                        s["reason"] = "Oververhit (F&G >= 80 & hoge RSI)"
                        continue
                    cat_role = s.get("_catalyst_role") or (
                        "BOLLINGER_DIP" if s.get("regime") in ("RANGE", "REBOUND", "BOLLINGER_DIP")
                        else ("NEWS_SCOUT" if coin_boost.get(m, 0.0) >= 1.5 else "RS_TREND")
                    )
                    if catalyst_can_open_trade is not None:
                        pseudo_open = [{"role": (t.get("regime") if t.get("regime") in ("NEWS_SCOUT", "RS_TREND", "BOLLINGER_DIP") else "RS_TREND")} for t in self.open_trades()]
                        ok_role, role_reason = catalyst_can_open_trade(pseudo_open, cat_role, self.max_positions)
                        if not ok_role:
                            if self.funnel_tracker is not None:
                                self.funnel_tracker.drop(role_reason)
                            s["_entry"] = False
                            s["signal"] = "WACHT"
                            s["reason"] = f"Rol-limiet bereikt ({role_reason})"
                            continue
                    if m in self.watch_risk_coins and (cs["pnl"] < -0.15 or _fin(s.get("_mom_1h_pct"), 0.0) >= 8.0) and float(coin_boost.get(m, 0.0) or 0.0) < 2.5:
                        s["_entry"] = False
                        s["signal"] = "WACHT"
                        s["reason"] = f"Watchlist/spike-fade bescherming op {m}"
                        continue
                    if s.get("regime") in ("RANGE", "REBOUND", "BOLLINGER_DIP"):
                        z_val = _fin(s.get("zscore"), 0.0)
                        if abs(z_val) < 1e-9:
                            bbm_f = _fin(s.get("bbm"), 0.0)
                            bbl_f = _fin(s.get("bbl"), 0.0)
                            half_band = abs(bbm_f - bbl_f)
                            px_f = _fin(s.get("price"), 0.0)
                            if half_band > 0 and px_f > 0:
                                z_val = max(-4.0, min(4.0, (px_f - bbm_f) / (half_band / 2.0)))
                        rsi_f = _fin(s.get("rsi"), 50.0)
                        adx_f = _fin(s.get("adx"), 25.0)
                        vol_f = _fin(s.get("vol_ratio"), 1.0)
                        mr_ok, mr_reason = None, ""
                        if _HAS_QUANT_SUITE:
                            try:
                                mr_ok, mr_reason = passes_mean_reversion_filter(
                                    zscore=z_val, rsi=rsi_f, adx=adx_f, vol_ratio=vol_f,
                                )
                            except TypeError:
                                try:
                                    mr_ok, mr_reason = passes_mean_reversion_filter(z_val, rsi_f, adx_f)
                                except Exception:
                                    mr_ok = None
                            except Exception:
                                mr_ok = None
                        if mr_ok is None:
                            mr_ok = (z_val <= -1.35) and (rsi_f <= 38.0) and (adx_f <= 28.0) and (vol_f >= 0.85)
                            mr_reason = f"Z={z_val:.2f}, RSI={rsi_f:.1f}, ADX={adx_f:.1f}"
                            fng_now = int(sent.get("fng_score") or 50)
                        size_mult = 0.5 if (s.get("regime") == "BOLLINGER_DIP" and fng_now < 20) else 1.0
                        if not mr_ok:
                            s["_entry"] = False
                            s["signal"] = "WACHT"
                            s["reason"] = f"Z-score/MR-filter: {mr_reason}"
                            continue
                    if sent["breadth_pct"] < 30.0 and _fin(s.get("win_prob"), 50.0) < 52.0 and float(coin_boost.get(m, 0.0) or 0.0) < 1.5:
                        s["_entry"] = False
                        s["signal"] = "WACHT"
                        s["reason"] = f"Kansinschatting {s.get('win_prob', 0):.0f}% < 52% bij zwakke breedte ({sent['breadth_pct']}%)"
                        continue
                        
                    if s.get("regime") in ("REBOUND", "BOLLINGER_DIP", "RANGE") and (sent["breadth_pct"] < 35.0 or sent["fng_score"] <= 20):
                        vr_chk = _fin(s.get("vol_ratio"), 0.0)
                        bbp_chk = _fin(s.get("_bb_pos_pct"), 0.5)
                        rsi_chk = _fin(s.get("rsi"), 50.0)
                        z_chk = _fin(s.get("zscore"), 0.0)
                        extreme_fear_dip = sent["fng_score"] <= 15 or (sent["fng_score"] <= 20 and sent["breadth_pct"] < 30.0)
                        is_bb_dip = s.get("regime") == "BOLLINGER_DIP"
                        bad_dip = (
                            (vr_chk < (1.55 if extreme_fear_dip else 1.35))
                            or (bbp_chk > (0.08 if extreme_fear_dip else 0.12))
                            or (rsi_chk > (29.5 if extreme_fear_dip else 32.0))
                            or (z_chk > (-1.80 if extreme_fear_dip else -1.60))
                            or (is_bb_dip and sent["fng_score"] <= 20 and (rsi_chk > 28.0 or z_chk > -1.85))
                        )
                        if bad_dip:
                            s["_entry"] = False
                            s["signal"] = "WACHT"
                            s["reason"] = f"Extreme Fear/Breedte-dipfilter (F&G {sent['fng_score']}, breedte {sent['breadth_pct']}%, RSI {rsi_chk:.1f}, Z {z_chk:.2f})"
                            continue
                    is_fast_mover = bool(
                    abs(_fin(s.get("ret_1h", s.get("chg_1h")), 0.0)) >= 0.025
                    or abs(_fin(s.get("ret_4h", s.get("chg_4h")), 0.0)) >= 0.045
                    )
                    fast_rsi = _fin(s.get("rsi"), 50.0)
                    fast_boost = _fin(s.get("fast_boost"), 0.0)
                    if is_fast_mover and sent["breadth_pct"] >= 35.0 and fast_rsi <= 68.0:
                        size_mult *= 1.12 if fast_boost > 0 else 1.06
                    if s.get("regime") == "BOLLINGER_DIP" and sent["fng_score"] <= 15:
                        size_mult *= 0.85
                        s["_v2_stop_mult"] = max(float(s.get("_v2_stop_mult") or 0.0), 3.35)
                    mdp_gamma = 0.92
                    mdp_wp = _fin(s.get("win_prob"), 52.0) / 100.0
                    mdp_rsi = _fin(s.get("rsi"), 50.0)
                    mdp_z = _fin(s.get("zscore"), 0.0)
                    mdp_vr = _fin(s.get("vol_ratio"), 1.0)
                    mdp_fee_drag_pct = 0.22
                    mdp_exp_up_pct = max(0.35, min(2.80, (1.10 + max(0.0, mdp_vr - 1.0) * 0.45) * (0.85 if sent["breadth_pct"] < 35.0 else 1.05)))
                    mdp_exp_dn_pct = max(0.45, min(2.50, (1.15 if sent["fng_score"] > 20 else 1.45) * (1.15 if sent["breadth_pct"] < 30.0 else 0.95)))
                    mdp_r_buy = (mdp_wp * mdp_exp_up_pct) - ((1.0 - mdp_wp) * mdp_exp_dn_pct) - mdp_fee_drag_pct
                    mdp_r_wait = mdp_gamma * (0.18 if (sent["breadth_pct"] < 30.0 or mdp_rsi > 66.0 or mdp_z > 1.4) else 0.04)
                    if mdp_r_wait > mdp_r_buy:
                        s["_entry"] = False
                        s["signal"] = "WACHT"
                        s["reason"] = f"MDP kiest WACHT (E[R_wacht]={mdp_r_wait:+.2f}% > E[R_koop]={mdp_r_buy:+.2f}%)"
                        continue

                    news_note = f"nieuws +{coin_boost[m]:.1f}" if coin_boost.get(m, 0.0) > 0 else ""
                    if _HAS_EXEC_BRIDGE and evaluate_execution is not None:
                        decision = evaluate_execution(
                            self,
                            getattr(self, "friday_desk", None),
                            market=m,
                            side="buy",
                            regime=str(s.get("regime") or "SCAN_KOOP"),
                            rationale=f"{s.get('regime', '-')} (RSI {s.get('rsi', '-')}) — {s.get('reason', '')}",
                            sent=sent,
                        )
                        if decision.get("action") in ("vetoed", "duplicate", "skip", "queued_proposal"):
                            continue
                    if self._should_route_to_friday_proposal(sent):
                        self._submit_friday_proposal_if_available(
                            m, side="buy", regime=str(s.get("regime") or "SCAN_KOOP"),
                            rationale=f"{s.get('regime', '-')} (RSI {s.get('rsi', '-')}) — {s.get('reason', '')}"
                        )
                    elif self._open(m, s["price"], s["_atr"], version, p, eq, s.get("regime"), sent=sent, news_note=news_note, size_mult=size_mult, stop_mult_override=s.get("_v2_stop_mult")):
                        open_m.add(m)
                        open_count += 1
                        buys_this_scan += 1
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

    # ------------------------------------------------------------------ backtest-data
    def _backtest_bundle(self, bars=None):
        bars = int(bars or self.backtest_bars)
        with self._bt_lock:
            raw_c = self._bt_cache
            c = raw_c if isinstance(raw_c, dict) else {}
            if c and c.get("bars") == bars and time.time() - float(c.get("ts") or 0.0) < 1800:
                return c
            raw_markets = self._top_liquid_eur_markets(limit=25)
            markets = [m for m in raw_markets if isinstance(m, str)] if isinstance(raw_markets, (list, tuple)) else []
            raw_btc = self.history("BTC-EUR", "15m", bars)
            btc = raw_btc if hasattr(raw_btc, "__len__") and not isinstance(raw_btc, (str, bytes, dict)) else []
            if len(btc) < 300:
                raise RuntimeError("Te weinig BTC-data voor backtest")
            drop = pd.DataFrame({"ts": btc["ts"], "btc_drop": (btc["close"].pct_change(4) * 100)})
            btc_roc = pd.DataFrame({"ts": btc["ts"], "btc_roc48": (btc["close"] / btc["close"].shift(48) - 1.0) * 100.0})
            data = {}
            for m in markets:
                try:
                    raw_d15 = btc if m == "BTC-EUR" else self.history(m, "15m", bars)
                    d15 = raw_d15 if hasattr(raw_d15, "__len__") and not isinstance(raw_d15, (str, bytes, dict)) else []
                    if len(d15) < 300:
                        continue
                    raw_d4 = self.history(m, "4h", max(300, bars // 16 + 120))
                    d4 = add_4h_indicators(raw_d4)
                    h4 = pd.DataFrame({"ts": d4["ts"] + 4 * 3600_000 - 15 * 60_000, "h4c": d4["close"], "h4e50": d4["ema50"]})
                    d = add_v2_indicators(d15)
                    d = pd.merge_asof(d.sort_values("ts"), h4.sort_values("ts"), on="ts")
                    d = pd.merge_asof(d, drop.sort_values("ts"), on="ts")
                    d = pd.merge_asof(d, btc_roc.sort_values("ts"), on="ts")
                    d["rs48"] = d["roc48"] - d["btc_roc48"].fillna(d["roc48"])
                    data[m] = d
                except Exception:
                    if RATE_GUARD.pause_left() > 0:
                        raise RuntimeError("Backtest-data onvolledig door Bitvavo rate-limit pauze; later opnieuw")
                    continue
            if not data:
                raise RuntimeError("Geen backtest-data beschikbaar")

            ups = {}
            for m, d in data.items():
                s = (d["h4c"] > d["h4e50"]).astype(float).where(d["h4c"].notna() & d["h4e50"].notna())
                s.index = d["ts"].to_numpy()
                ups[m] = s
            breadth = pd.DataFrame(ups).sort_index().ffill().mean(axis=1, skipna=True) * 100.0
            for m, d in data.items():
                d["breadth"] = breadth.reindex(d["ts"].to_numpy()).to_numpy()

            pm = build_portfolio_matrix(data)
            if pm is None:
                raise RuntimeError("Backtest-matrix is leeg")
            pm_d = pm if isinstance(pm, dict) else {}
            pm_markets = pm_d.get("markets") if isinstance(pm_d.get("markets"), (list, tuple)) else []
            pm_ts = pm_d.get("ts") if hasattr(pm_d.get("ts"), "__len__") and not isinstance(pm_d.get("ts"), (str, bytes, dict)) else []
            bundle = {"pm": pm, "ts": time.time(), "bars": bars, "markets": list(pm_markets)}
            self._bt_cache = bundle
            self._say(f"Backtest-data geladen: {len(data)}/{len(markets)} markten, {bars} bars/markt, {len(pm_ts)} events")
            return bundle

    def _reset_holdout_budget(self):
        self._set("holdout_looks", "0")
        self._set("holdout_looked_params", "[]")

    def _holdout_start(self, t0, t1):
        span = max(1.0, t1 - t0)
        raw = self._get("holdout_start_ts")
        hs = float(raw) if raw else None
        seen = float(self._get("holdout_seen_until_ts", "0") or 0.0)
        looks = int(float(self._get("holdout_looks", "0") or 0))
        g = self.gate
        fresh_ms = g["holdout_fresh_days"] * 86400_000.0
        # Budget op + genoeg NIEUWE data sinds de laatste look: hold-out start vanaf dat punt (echt ongezien).
        if hs is not None and looks >= g["max_holdout_looks"] and seen > 0 and (t1 - seen) >= fresh_ms:
            hs = seen
            self._set("holdout_start_ts", int(hs))
            self._reset_holdout_budget()
            self._say("Hold-out vernieuwd: budget was op en er is genoeg nieuwe data sinds de laatste look")
            return float(hs)
        in_range = hs is not None and (t0 + 0.35 * span <= hs <= t1 - 0.10 * span)
        pinned_fresh = hs is not None and seen > 0 and abs(hs - seen) < 1.0
        if hs is None or not (in_range or pinned_fresh):
            hs = float(int(t0 + 0.70 * span))
            self._set("holdout_start_ts", int(hs))
            if seen <= 0 or hs >= seen:
                self._reset_holdout_budget()
                self._say("Hold-out opnieuw verankerd (budget gereset)")
            else:
                self._say("Hold-out opnieuw verankerd; overlapt al bekeken data, dus het budget wordt NIET gereset")
        return float(hs)

    def _zones(self, pm):
        pm_d = pm if isinstance(pm, dict) else {}
        raw_ts = pm_d.get("ts")
        ts_list = list(raw_ts) if hasattr(raw_ts, "__iter__") and not isinstance(raw_ts, (str, bytes, dict)) else []
        if not ts_list:
            ts_list = [0.0, 1.0]
        t0 = float(ts_list[0])
        end = float(ts_list[-1]) + 1.0
        hs = self._holdout_start(t0, end)
        t_v = t0 + 0.60 * (hs - t0)
        t_mid = t0 + 0.50 * (hs - t0)
        span = end - t0
        folds = [(t0 + i * span / 4.0, t0 + (i + 1) * span / 4.0) for i in range(4)]

        def days(a, b):
            return max(0.01, (b - a) / 86400_000.0)

        return {
            "t0": t0, "end": end, "hs": hs, "t_v": t_v, "t_mid": t_mid, "folds": folds,
            "days": {
                "total": round(days(t0, end), 1), "is": round(days(t0, t_v), 1),
                "val": round(days(t_v, hs), 1), "rec": round(days(t_mid, hs), 1),
                "hold": round(days(hs, end), 1),
            },
        }

    @staticmethod
    def _monthly(pct, days):
        return pct * 30.0 / max(days, 0.01)

    def _sim(self, pm, p, a=None, b=None, mult=1.0, trades=False):
        return simulate_portfolio_v2(
            pm, p, self.start_capital, self.position_pct, self.max_positions,
            min_order=self.min_order, start_ts=a, end_ts=b, fee=FEE * mult, slip=SLIP * mult,
            cooldown_sec=self.coin_stop_cooldown_sec, return_trades=trades,
        )

    def backtest_params(self, params, bundle=None):
        p_in = params if isinstance(params, dict) else {}
        p = sanitize_params({**p_in, "engine": V2_ENGINE})
        raw_bundle = bundle if bundle is not None else self._backtest_bundle()
        b_map = raw_bundle if isinstance(raw_bundle, dict) else {}
        pm = b_map.get("pm")
        if not isinstance(pm, dict):
            pm = {}
        raw_z = self._zones(pm)
        z = raw_z if isinstance(raw_z, dict) else {}
        raw_d = z.get("days")
        d = raw_d if isinstance(raw_d, dict) else {}

        raw_val = self._sim(pm, p, z.get("t_v"), z.get("hs"), trades=True)
        val = raw_val if isinstance(raw_val, dict) else {}
        raw_pnls = val.pop("trade_pnls", []) if isinstance(val, dict) else []
        val_pnls = raw_pnls if isinstance(raw_pnls, (list, tuple)) else []
        val_cvar = compute_cvar(val_pnls, alpha=0.05)
        val_net = _fin(val.get("net_pnl_pct"), 0.0)
        val_trades = _fin(val.get("trades"), 0.0)
        val_dd = _fin(val.get("max_dd_pct"), 0.0)
        val_m = self._monthly(val_net, d.get("val"))
        val_ok = val_trades >= 6 and val_net > 0 and val_dd > -10.0
        skipped = not val_ok
        if val_ok:
            raw_ins = self._sim(pm, p, z.get("t0"), z.get("t_v"))
            ins = raw_ins if isinstance(raw_ins, dict) else {}
            raw_rec = self._sim(pm, p, z.get("t_mid"), z.get("hs"))
            rec = raw_rec if isinstance(raw_rec, dict) else {}
            ins_net = _fin(ins.get("net_pnl_pct"), 0.0)
            ins_dd = _fin(ins.get("max_dd_pct"), 0.0)
            ins_trades = _fin(ins.get("trades"), 0.0)
            rec_net = _fin(rec.get("net_pnl_pct"), 0.0)
            ins_m = self._monthly(ins_net, d.get("is"))
            rec_m = self._monthly(rec_net, d.get("rec"))
            dd_ref = min(val_dd, ins_dd)
            # Staartrisico-penalty op CVaR-95% (uitgedrukt in % van startkapitaal)
            cvar_penalty = min(0.0, (_fin(val_cvar, 0.0) / max(1.0, float(self.start_capital or 1.0))) * 100.0) * 1.5
            score = 0.5 * val_m + 0.3 * ins_m + 0.2 * rec_m + 0.5 * dd_ref + cvar_penalty
            score -= 1.5 if ins_trades < 10 else 0.0
            robust = ins_dd > -12.0 and rec_net >= -2.0
        else:
            ins, rec = _empty_metrics(), _empty_metrics()
            near_miss_bonus = -1.5 if (val_trades >= 4 and val_net >= -2.5 and val_dd > -12.0) else -5.0
            score = val_m + 0.5 * val_dd + near_miss_bonus
            robust = False
        return {
            "params": p,
            "in_sample": ins,
            "out_of_sample": val,
            "recent_window": rec,
            "portfolio_oos": val,
            "cvar_95_eur": val_cvar,
            "score": round(_fin(score, 0.0), 3),
            "robust": bool(robust),
            "skipped": bool(skipped),
        }
        
    # ------------------------------------------------------------------ validatiepoort
    @staticmethod
    def _perturb_params(p, rng, rel=0.10):
        q = dict(p)
        for k in PARAM_BOUNDS_V2:
            q[k] = float(p[k]) * (1.0 + rng.uniform(-rel, rel))
        return sanitize_params({**q, "engine": V2_ENGINE})

    def validate_candidate(self, params, bundle=None, fail_fast=False):
        raw_bundle = bundle if bundle is not None else self._backtest_bundle()
        b_map = raw_bundle if isinstance(raw_bundle, dict) else {}
        pm = b_map.get("pm")
        if not isinstance(pm, dict):
            pm = {}
        raw_z = self._zones(pm)
        z = raw_z if isinstance(raw_z, dict) else {}
        p_in = params if isinstance(params, dict) else {}
        p = sanitize_params({**p_in, "engine": V2_ENGINE})
        g = self.gate
        reasons = []
        looks = int(float(self._get("holdout_looks", "0") or 0))
        out = {
            "validated_at": now_iso(), "validated_ts": time.time(),
            "zones_days": z.get("days"), "holdout_looks": looks,
        }

        def finish():
            out["passed"] = not reasons
            out["reasons"] = reasons
            return out

        # 1. Pre-holdout [t0, hs): volledige periode vóór hold-out, CVaR-95%, 2x kostenstress & folds
        pre_ho = self._sim(pm, p, z["t0"], z["hs"], trades=True)
        pnls = pre_ho.pop("trade_pnls", [])
        cvar_95 = compute_cvar(pnls, alpha=0.05)
        pre_ho["cvar_95_eur"] = cvar_95
        out["full"] = pre_ho
        out["cvar_95_eur"] = cvar_95
        out["trade_pnls"] = pnls
        if pre_ho["trades"] < g["min_trades"]:
            reasons.append(f"pre-holdout: te weinig trades ({pre_ho['trades']} < {g['min_trades']})")
        if pre_ho["net_pnl_pct"] <= 0:
            reasons.append(f"pre-holdout: geen winst ({pre_ho['net_pnl_pct']:+.2f}% vs baseline 0.00%)")
        if pre_ho["max_dd_pct"] <= -g["max_dd"]:
            reasons.append(f"pre-holdout: drawdown {pre_ho['max_dd_pct']}%")
        max_cvar_loss = -max(0.50, self.start_capital * 0.025)
        if cvar_95 is not None and cvar_95 < max_cvar_loss:
            reasons.append(f"staartrisico CVaR-95%: {cvar_95:+.2f} EUR per slechtste trade (limiet {max_cvar_loss:+.2f} EUR)")
        if reasons and fail_fast:
            return finish()

        stress = self._sim(pm, p, z["t0"], z["hs"], mult=2.0)
        out["stress_2x"] = stress
        if stress["net_pnl_pct"] <= 0:
            reasons.append(f"kostenstress (2x fees) pre-holdout: geen winst ({stress['net_pnl_pct']:+.2f}%)")
        if reasons and fail_fast:
            return finish()

        pre_span = max(1.0, z["hs"] - z["t0"])
        pre_folds = [(z["t0"] + i * pre_span / 4.0, z["t0"] + (i + 1) * pre_span / 4.0) for i in range(4)]
        folds = [self._sim(pm, p, a, b) for a, b in pre_folds]
        pos_folds = sum(1 for f in folds if f["net_pnl_pct"] > 0)
        out["folds"] = [
            {"trades": f["trades"], "net_pnl_pct": f["net_pnl_pct"], "max_dd_pct": f["max_dd_pct"]}
            for f in folds
        ]
        out["folds_positive"] = pos_folds
        if pos_folds < g["min_folds"]:
            reasons.append(f"folds pre-holdout: slechts {pos_folds}/{len(folds)} perioden positief (minimaal {g['min_folds']})")
        if reasons and fail_fast:
            return finish()

        if g["neighbors"] > 0:
            seed = int(hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:8], 16)
            rng = random.Random(seed)
            res = [self._sim(pm, self._perturb_params(p, rng), z["t0"], z["hs"])["net_pnl_pct"] for _ in range(g["neighbors"])]
            frac = sum(1 for x in res if x > 0) / len(res)
            med = float(np.median(res))
            out["neighbors"] = {"n": len(res), "positive_frac": round(frac, 2), "median_pnl_pct": round(med, 2)}
            if frac < g["neighbor_min_frac"] or med < 0:
                reasons.append(f"parameter-buren pre-holdout: {frac:.0%} winstgevend, mediaan {med:+.2f}% (fragiele parameters)")
            if reasons and fail_fast:
                return finish()

        if len(pnls) >= 10:
            arr = np.asarray(pnls, dtype=float)
            rng_np = np.random.default_rng(12345)
            idx = rng_np.integers(0, len(arr), size=(1000, len(arr)))
            ci = float(np.percentile(arr[idx].mean(axis=1), g["bootstrap_pctl"]))
            out["bootstrap"] = {"pctl": g["bootstrap_pctl"], "mean_eur_per_trade_low": round(_fin(ci), 4), "n": len(arr)}
            if g["require_bootstrap"] and ci <= 0:
                reasons.append(f"bootstrap pre-holdout: p{g['bootstrap_pctl']:.0f} van gemiddelde trade {ci:+.4f} EUR is niet > 0 (edge niet aantoonbaar)")
        else:
            out["bootstrap"] = {"pctl": g["bootstrap_pctl"], "mean_eur_per_trade_low": None, "n": len(pnls)}
        if reasons and fail_fast:
            return finish()

        if reasons:
            return finish()

        # 2. Hold-out evaluatie [hs, end) met een budget per UNIEK parameterset (punt 1)
        phash = hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]
        try:
            looked = list(json.loads(self._get("holdout_looked_params", "[]") or "[]"))
        except Exception as e:
            log_swallowed("holdout.looked_params", e)
            looked = []
        max_looks = g["max_holdout_looks"]
        if phash not in looked:
            if len(looked) >= max_looks:
                out["holdout_budget_exhausted"] = True
                out["holdout_budget"] = {"used": len(looked), "max": max_looks}
                reasons.append(
                    f"hold-out-budget op ({len(looked)}/{max_looks} unieke strategieën gezien): "
                    f"wacht tot er {self.gate['holdout_fresh_days']:.0f} dagen nieuwe data is"
                )
                return finish()
            looked.append(phash)
            self._set("holdout_looked_params", json.dumps(looked))
        looks = len(looked)
        self._set("holdout_looks", looks)
        self._set("holdout_seen_until_ts", int(max(float(self._get("holdout_seen_until_ts", "0") or 0.0), z["end"])))
        out["holdout_looks"] = looks
        out["holdout_budget"] = {"used": looks, "max": max_looks}

        ho = self._sim(pm, p, z["hs"], z["end"])
        out["holdout"] = ho
        if ho["trades"] < g["min_holdout_trades"]:
            reasons.append(f"hold-out: te weinig trades ({ho['trades']} < {g['min_holdout_trades']})")
        if ho["net_pnl_pct"] <= 0:
            reasons.append(f"hold-out: geen winst ({ho['net_pnl_pct']:+.2f}%)")
        if ho.get("profit_factor") is not None and ho["profit_factor"] < g["min_pf"]:
            reasons.append(f"hold-out: profit factor {ho['profit_factor']} < {g['min_pf']}")
        if ho["max_dd_pct"] <= -g["max_dd"]:
            reasons.append(f"hold-out: drawdown {ho['max_dd_pct']}%")
        if reasons and fail_fast:
            return finish()

        return finish()

    def get_validation_state(self):
        return {
            "holdout_start_ts": int(float(self._get("holdout_start_ts", "0") or 0)),
            "holdout_looks": int(float(self._get("holdout_looks", "0") or 0)),
            "holdout_budget_max": self.gate["max_holdout_looks"],
            "holdout_seen_until_ts": int(float(self._get("holdout_seen_until_ts", "0") or 0)),
            "gate_config": dict(self.gate),
            "switch_cooldown_h": self.switch_cooldown_h,
            "last_switch_ts": float(self._get("last_switch_ts", "0") or 0),
            "entries_paused": self._get("entries_paused") == "1",
        }

    # ------------------------------------------------------------------ strategie-opslag
    def _strategy_exists(self, params):
        p = sanitize_params({**params, "engine": V2_ENGINE})
        with self._conn() as c:
            rows = c.execute("SELECT params FROM strategies WHERE status IN ('candidate','active')").fetchall()
        for r in rows:
            try:
                if sanitize_params(json.loads(r["params"])) == p:
                    return True
            except Exception as e:
                log_swallowed("strategy.exists_parse", e)
                continue
        return False

    def _prune_strategies(self):
        with self.lock, self._conn() as c:
            cands = c.execute("SELECT version FROM strategies WHERE status='candidate' ORDER BY version DESC").fetchall()
            for r in cands[self.max_candidates:]:
                c.execute("UPDATE strategies SET status='retired' WHERE version=?", (r["version"],))
            rej = c.execute("SELECT version FROM strategies WHERE status='rejected' ORDER BY version DESC").fetchall()
            for r in rej[10:]:
                c.execute("UPDATE strategies SET status='retired' WHERE version=?", (r["version"],))

    def _insert_strategy(self, params, status, source, score, backtest, rationale, label):
        with self.lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO strategies(params,status,source,score,backtest,rationale,created_at,label) VALUES(?,?,?,?,?,?,?,?)",
                (json.dumps(params), status, source, score, json.dumps(backtest), str(rationale)[:500], now_iso(), label),
            )
            version = cur.lastrowid
        self._prune_strategies()
        return version

    def _store_gate(self, version, gate):
        with self.lock, self._conn() as c:
            row = c.execute("SELECT backtest FROM strategies WHERE version=?", (version,)).fetchone()
            if not row:
                return
            bt = json.loads(row["backtest"]) if row["backtest"] else {}
            bt["gate"] = gate
            c.execute("UPDATE strategies SET backtest=? WHERE version=?", (json.dumps(bt), version))

    def validate_version(self, version):
        with self._conn() as c:
            row = c.execute("SELECT version, params FROM strategies WHERE version=?", (int(version),)).fetchone()
        if not row:
            raise ValueError(f"Strategieversie v{version} bestaat niet")
        params = sanitize_params(json.loads(row["params"]))
        if not is_v2(params):
            raise ValueError("Alleen V2-strategieën kunnen worden gevalideerd")
        gate = self.validate_candidate(params, fail_fast=False)
        self._store_gate(row["version"], gate)
        self._say(f"Validatie v{row['version']}: {'GESLAAGD' if gate['passed'] else 'AFGEWEZEN'} {'; '.join(gate['reasons'][:3])}")
        return gate

    # ------------------------------------------------------------------ Idea Factory
    @staticmethod
    def _mutate(base, overrides, rng, intensity=0.42, scale=0.10, partner=None):
        c = dict(base)
        c.update(overrides)
        for k, (lo, hi, typ) in PARAM_BOUNDS_V2.items():
            if partner and k in partner and rng.random() < 0.25:
                c[k] = 0.5 * (float(c[k]) + float(partner[k]))
            if rng.random() < intensity:
                step = (hi - lo) * scale
                val = min(hi, max(lo, rng.gauss(float(c[k]), step)))
                c[k] = int(round(val)) if typ is int else round(val, 2)
        return sanitize_params({**c, "engine": V2_ENGINE})

    @staticmethod
    def _param_distance(p1, p2):
        dist = 0.0
        cnt = 0
        for k, (lo, hi, _) in PARAM_BOUNDS_V2.items():
            span = max(1e-6, float(hi - lo))
            dist += abs(float(p1.get(k, lo)) - float(p2.get(k, lo))) / span
            cnt += 1
        return dist / max(1, cnt)

    def run_idea_factory(self, iterations=None, promote_best=True):
        with self.lock:
            if self._factory_running:
                return self.get_idea_factory_state()
            self._factory_running = True
        try:
            iters = max(20, min(400, int(iterations or self.auto_factory_iterations)))
            bundle = self._backtest_bundle()
            _, cur = self.active_strategy()
            base_p = cur if is_v2(cur) else dict(DEFAULT_PARAMS_V2)
            seed = int(time.time())
            rng = random.Random(seed)

            results, bts, seen, accepted_params = [], {}, set(), []
            raw_sent_now = self.get_sentiment_context()
            sent_now = raw_sent_now if isinstance(raw_sent_now, dict) else {}
            seed_p = dict(base_p)
            raw_rep_now = self.build_improvement_report()
            rep_now = raw_rep_now.get("report") if isinstance(raw_rep_now, dict) and isinstance(raw_rep_now.get("report"), dict) else {}
            closed_sum_now = rep_now.get("closed_trades_summary") if isinstance(rep_now.get("closed_trades_summary"), dict) else {}
            by_exit_now = closed_sum_now.get("by_exit_reason") if isinstance(closed_sum_now.get("by_exit_reason"), dict) else {}
            stop_exit_now = by_exit_now.get("stop") if isinstance(by_exit_now.get("stop"), dict) else {}
            trail_exit_now = by_exit_now.get("trailing_stop") if isinstance(by_exit_now.get("trailing_stop"), dict) else {}
            stop_loss_now = float(stop_exit_now.get("pnl_eur") or 0.0) + float(trail_exit_now.get("pnl_eur") or 0.0)
            if stop_loss_now < 0:
                seed_p["atr_stop"] = round(min(4.5, float(seed_p.get("atr_stop", 2.75) or 2.75) * 1.12), 2)
                seed_p["atr_trail"] = round(min(4.2, float(seed_p.get("atr_trail", 2.35) or 2.35) * 1.10), 2)
                seed_p["adx_trend"] = round(min(38.0, float(seed_p.get("adx_trend", 23.0) or 23.0) + 1.5), 1)
                seed_p["adx_range"] = round(max(12.0, float(seed_p.get("adx_range", 22.0) or 22.0) - 1.5), 1)
            if float(sent_now.get("breadth_pct", 50.0) or 50.0) < 35.0 or int(float(sent_now.get("fng_score", 50) or 50)) <= 20:
                seed_p["rsi_range_max"] = round(max(18.0, float(seed_p.get("rsi_range_max", 36.0) or 36.0) - 4.0), 1)
                seed_p["be_trigger_pct"] = round(max(0.9, float(seed_p.get("be_trigger_pct", 1.35) or 1.35) - 0.20), 2)
                seed_p = sanitize_params(seed_p)
            fng_now = int(float(sent_now.get("fng_score", 50) or 50))
            rng_cnt_now = int(float(sent_now.get("range_count", 0) or 0))
            trd_cnt_now = int(float(sent_now.get("trend_count", 0) or 0))
            if fng_now <= 25 or rng_cnt_now > trd_cnt_now:
                seed_p["rsi_range_max"] = round(max(18.0, float(seed_p.get("rsi_range_max", 36.0) or 36.0) - 3.0), 1)
                seed_p["atr_stop"] = round(min(4.5, float(seed_p.get("atr_stop", 2.75) or 2.75) * 1.08), 2)
                seed_p["atr_trail"] = round(min(4.2, float(seed_p.get("atr_trail", 2.35) or 2.35) * 1.08), 2)
                seed_p = sanitize_params(seed_p)
                arch_keys = [
                    "range_bb_mid_exit",
                    "bollinger_mean_reversion",
                    "dip_mean_reversion",
                    "tight_risk_lock",
                ]
            else:
                arch_keys = list(IDEA_ARCHETYPES.keys())
            for i in range(iters):
                arch = IDEA_ARCHETYPES.get(arch_keys[i % len(arch_keys)], {})
                ov = arch.get("overrides") if isinstance(arch, dict) and isinstance(arch.get("overrides"), dict) else {}
                if i == 0:
                    candidate = dict(seed_p)
                elif i < len(arch_keys):
                    candidate = sanitize_params({**seed_p, **ov, "engine": V2_ENGINE})
                else:
                    explore = i < (iters // 2)
                    partner = None
                    if results and not explore:
                        p_cand = results[rng.randrange(min(5, len(results)))]
                        if isinstance(p_cand, dict) and isinstance(p_cand.get("params"), dict):
                            partner = p_cand["params"]
                    candidate = self._mutate(
                        seed_p,
                        ov,
                        rng,
                        intensity=0.50 if explore else 0.30,
                        scale=0.12 if explore else 0.04,
                        partner=partner,
                    )
                key = json.dumps(candidate, sort_keys=True)
                if key in seen:
                    continue
                if i >= len(arch_keys) and any(self._param_distance(candidate, prev) < 0.025 for prev in accepted_params[-30:]):
                    continue
                seen.add(key)
                accepted_params.append(candidate)

                bt = self.backtest_params(candidate, bundle=bundle)
                bt_d = bt if isinstance(bt, dict) else {}
                oos = bt_d.get("out_of_sample") if isinstance(bt_d.get("out_of_sample"), dict) else {}
                ins = bt_d.get("in_sample") if isinstance(bt_d.get("in_sample"), dict) else {}
                rec = bt_d.get("recent_window") if isinstance(bt_d.get("recent_window"), dict) else {}
                rid = f"IF-{len(results) + 1:03d}"
                bts[rid] = bt_d
                arch_label = str(arch.get("label") or "onbekend") if isinstance(arch, dict) else "onbekend"
                results.append({
                    "id": rid,
                    "archetype": "Seed-V2" if i == 0 else arch_label,
                    "score": bt_d.get("score"),
                    "robust": bool(bt_d.get("robust")),
                    "oos_pnl_pct": oos.get("net_pnl_pct", 0.0),
                    "oos_win_rate": oos.get("win_rate", 0.0),
                    "oos_dd_pct": oos.get("max_dd_pct", 0.0),
                    "oos_trades": oos.get("trades", 0),
                    "pf_oos_pnl_pct": oos.get("net_pnl_pct", 0.0),
                    "pf_oos_dd_pct": oos.get("max_dd_pct", 0.0),
                    "pf_oos_trades": oos.get("trades", 0),
                    "recent_pnl_pct": rec.get("net_pnl_pct", 0.0),
                    "ins_pnl_pct": ins.get("net_pnl_pct", 0.0),
                    "gate": None,
                    "params": candidate,
                })

            dict_results = [r for r in results if isinstance(r, dict)]
            dict_results.sort(key=lambda r: (1 if r.get("robust") else 0, float(r.get("score") or -999.0)), reverse=True)
            top_5 = dict_results[:5]

            try:
                raw_prev = self._get("idea_factory_state", "{}") or "{}"
                parsed_prev = json.loads(raw_prev) if isinstance(raw_prev, str) else raw_prev
                while isinstance(parsed_prev, str):
                    parsed_prev = json.loads(parsed_prev)
                prev_state = parsed_prev if isinstance(parsed_prev, dict) else {}
            except Exception:
                prev_state = {}
            total_tested = int(float(prev_state.get("total_tested", 0) or 0)) + len(dict_results)

            promoted_versions = []
            if promote_best:
                validated = 0
                for r in dict_results:
                    if not isinstance(r, dict):
                        continue
                    if validated >= self.gate["max_validations"] or not r.get("robust"):
                        break
                    r_params = r.get("params")
                    if not isinstance(r_params, dict):
                        continue
                    validated += 1
                    gate = self.validate_candidate(r_params, bundle=bundle, fail_fast=True)
                    if not isinstance(gate, dict):
                        continue
                    reasons = gate.get("reasons") if isinstance(gate.get("reasons"), (list, tuple)) else []
                    r["gate"] = {"passed": bool(gate.get("passed")), "reasons": list(reasons)[:4]}
                    if gate.get("passed") and not self._strategy_exists(r_params):
                        ho = gate.get("holdout") if isinstance(gate.get("holdout"), dict) else {}
                        r_id = str(r.get("id") or "")
                        bt_item = bts.get(r_id) if isinstance(bts.get(r_id), dict) else {}
                        r_arch = str(r.get("archetype") or "onbekend")
                        v = self._insert_strategy(
                            r_params, "candidate", "idea_factory", r.get("score"),
                            {"candidate": bt_item, "gate": gate},
                            f"Idea Factory ({r_arch}): hold-out {_fin(ho.get('net_pnl_pct'), 0.0):+.2f}% "
                            f"({_fin(ho.get('trades'), 0):.0f}t), zoek-OOS {_fin(r.get('oos_pnl_pct'), 0.0):+.2f}%, folds {gate.get('folds_positive')}/4",
                            f"IF-{r_arch}",
                        )
                        promoted_versions.append(v)

            best = top_5[0] if (top_5 and isinstance(top_5[0], dict)) else None
            state_payload = {
                "last_run": now_iso(),
                "run_count": len(dict_results),
                "total_tested": total_tested,
                "archetypes_count": len(IDEA_ARCHETYPES),
                "top_5": top_5,
                "promoted_version": promoted_versions[0] if promoted_versions else None,
                "promoted_versions": promoted_versions,
                "seed": seed,
            }
            self._set("idea_factory_state", json.dumps(state_payload))
            if best:
                gate_txt = ""
                best_gate = best.get("gate")
                if isinstance(best_gate, dict):
                    gate_reasons = best_gate.get("reasons")
                    reason_str = "; ".join(str(x) for x in (gate_reasons if isinstance(gate_reasons, (list, tuple)) else [])[:2])
                    gate_txt = " | poort: " + ("GESLAAGD" if best_gate.get("passed") else "AFGEWEZEN " + reason_str)
                self._say(
                    f"Idea Factory klaar: {len(dict_results)} combinaties (totaal {total_tested}), beste: {best.get('archetype', 'onbekend')} "
                    f"(zoek-OOS {float(best.get('oos_pnl_pct') or 0.0):+.2f}%, score {best.get('score')}){gate_txt}"
                    + (f" -> kandidaten v{promoted_versions}" if promoted_versions else "")
                )
            return state_payload

        finally:
            with self.lock:
                self._factory_running = False

    def get_idea_factory_state(self):
        try:
            raw = self._get("idea_factory_state", "{}") or "{}"
            while isinstance(raw, str):
                raw = json.loads(raw)
            if not isinstance(raw, dict):
                raw = {}
        except Exception:
            raw = {}
        top_5 = raw.get("top_5", []) or []
        best_cand = raw.get("best_candidate") or (top_5[0] if top_5 else None)
        return {
            "running": bool(getattr(self, "_factory_running", False)),
            "last_run": raw.get("last_run"),
            "run_count": raw.get("run_count", 0),
            "total_tested": raw.get("total_tested", 0),
            "archetypes": [v["label"] for v in IDEA_ARCHETYPES.values()],
            "best_candidate": best_cand,
            "top_5": top_5,
            "promoted_version": raw.get("promoted_version"),
            "promoted_versions": raw.get("promoted_versions", []),
        }

    # ------------------------------------------------------------------ rapport
    def build_improvement_report(self):
        ver, p = self.active_strategy()
        sent = self.get_sentiment_context()
        news = self.get_news_overview()
        factory = self.get_idea_factory_state()
        with self._conn() as c:
            closed = [dict(r) for r in c.execute("SELECT * FROM trades WHERE status='closed' ORDER BY id DESC LIMIT 60")]
            cand_rows = [
                dict(r)
                for r in c.execute(
                    "SELECT version, label, source, score, rationale, created_at, backtest FROM strategies "
                    "WHERE status='candidate' ORDER BY version DESC LIMIT 12"
                ).fetchall()
            ]
        candidates = []
        for r in cand_rows:
            try:
                g = (json.loads(r.pop("backtest") or "{}") or {}).get("gate") or {}
            except Exception:
                g = {}
            r["gate_passed"] = bool(g.get("passed"))
            r["gate_validated_at"] = g.get("validated_at")
            candidates.append(r)
        candidates.sort(key=lambda r: (1 if r["gate_passed"] else 0, float(r["score"] or -999)), reverse=True)
        candidates = candidates[:5]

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

        suggestions = []
        stop_stats = by_reason.get("stop") or by_reason.get("trailing_stop")
        if stop_stats and stop_stats["pnl_eur"] < 0:
            suggestions.append("Stops leverden per saldo verlies op: test ruimere ATR-stop/trailing of strengere ADX/volume-instap in de Idea Factory.")
        if sent["breadth_pct"] < 35.0:
            suggestions.append(f"Lage marktbreedte ({sent['breadth_pct']}%): focus op range-dips en vermijd achter breakouts aan rennen in zwakke markten.")
        if news.get("coin_risk"):
            suggestions.append(f"Actieve nieuws-risico's op {', '.join(news['coin_risk'])}: houd deze markten uit nieuwe instappen.")
        if worst_coins and worst_coins[0][1] < -0.15:
            suggestions.append(f"Grootste druk op munten: {', '.join(f'{m} ({v:+.2f})' for m, v in worst_coins if v < 0)}.")
        if self._get("entries_paused") == "1":
            suggestions.append("Nieuwe instappen zijn gepauzeerd door de afwijkingsmonitor: controleer de strategie en hervat handmatig.")
        if not suggestions:
            suggestions.append("Systeem draait stabiel: laat kandidaten eerst de validatiepoort en een paper-periode doorlopen voordat je wisselt.")

        best_if = factory["top_5"][0] if factory.get("top_5") else None
        best_label = (
            f"{best_if['archetype']} (zoek-OOS {best_if['oos_pnl_pct']:+.2f}%, Recent {best_if.get('recent_pnl_pct', 0.0):+.2f}%, score {best_if['score']})"
            if best_if
            else "nog niet gedraaid"
        )
        cvar_live = compute_cvar([float(t.get("pnl_eur") or 0.0) for t in closed], alpha=0.05)
        paused_now = self._get("entries_paused") == "1"
        last_sw_ts = float(self._get("last_switch_ts", "0") or 0)
        cooldown_left_h = max(0.0, self.switch_cooldown_h - (time.time() - last_sw_ts) / 3600.0) if last_sw_ts else 0.0
        heavy_coins = self._heavy_loss_coins_locked()
        passed_cands = [c for c in candidates if c.get("gate_passed")]
        learning_lessons = []
        if by_reason.get("stop", {}).get("pnl_eur", 0.0) < 0 or by_reason.get("trailing_stop", {}).get("pnl_eur", 0.0) < 0:
            learning_lessons.append("Foutpatroon: stops/trailing-stops kostten saldo -> strengere dip-/momentum-poorten en lagere size in zwakke markten.")
        if heavy_coins:
            learning_lessons.append("Munt-leerregel actief: verliesmunten krijgen extra rem -> " + ", ".join(f"{k} ({v:+.2f})" for k, v in list(heavy_coins.items())[:3]))
        if paused_now:
            learning_lessons.append("Zelfbescherming: nieuwe instappen gepauzeerd door verliesreeks (afwijkingsmonitor).")
        if not passed_cands:
            learning_lessons.append(f"Versie v{ver} blijft actief: 0 kandidaten haalden de validatiepoort (cooldown nog {cooldown_left_h:.1f}u).")
        else:
            learning_lessons.append(f"{len(passed_cands)} kandidaat haalde de poort; wisselcooldown resterend: {cooldown_left_h:.1f}u.")
        if best_if:
            learning_lessons.append(
                f"Beste IF-kandidaat: {best_if.get('archetype')} (OOS {float(best_if.get('oos_pnl_pct') or 0.0):+.2f}%, score {best_if.get('score')})"
            )
        if by_regime.get("BOLLINGER_DIP", {}).get("pnl_eur", 0.0) < -5.0:
            learning_lessons.append(
                "Code-voorstel (engine.py): strengere Extreme Fear dip-poort & lagere size op BOLLINGER_DIP (terugkerend verliespatroon)."
            )
        if not passed_cands and best_if:
            learning_lessons.append(
                f"Promotie-check v{ver} -> v{ver + 1}: beste kandidaat heeft nog OOS {float(best_if.get('oos_pnl_pct') or 0.0):+.2f}% (vereist: positieve poort + edge)."
            )
        if not best_if:
            learning_lessons.append(
                "IF-status: nog geen afgeronde best_if in huidige sessie/run; check of de run afrondt zonder tussentijdse herstart."
            )
        if isinstance(p, dict) and p.get("size_pct") is not None:
            learning_lessons.append(
                f"Actieve/seed basis-size: size_pct={p.get('size_pct')}"
            )
        learning_lessons.append(
            f"v58-gereedheid: {'KLAAR VOOR PROMOTIE' if passed_cands else 'NOG IN LEERLUS (v57 blijft actief)'}"
            )
        suggestions.insert(0, "Leerstatus: " + " | ".join(learning_lessons))
        report_dict = {
            "generated_at": now_iso(),
            "mode": self.mode,
            "active_strategy": {"version": ver, "engine": p.get("engine"), "params": p},
            "candidates": candidates,
            "market_context": {
                "fng": f"{sent['fng_score']} ({sent['fng_label']})",
                "breadth_pct": sent["breadth_pct"],
                "trend_vs_range": f"{sent['trend_count']} TREND / {sent['range_count']} RANGE",
                "macro_risk_off": news.get("macro_risk_off"),
                "coin_risk": news.get("coin_risk", []),
            },
            "closed_trades_summary": {
                "sample_size": len(closed),
                "cvar_95_eur": cvar_live,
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
            "validation": self.get_validation_state(),
            "actionable_improvements": suggestions,
        }

        lines = [
            f"=== BOT VERBETER-LOG ({report_dict['generated_at']}) ===",
            f"Mode: {self.mode} | Actieve strategie: v{ver} ({p.get('engine')})",
            f"Markt: F&G {sent['fng_score']} ({sent['fng_label']}) | Breedte {sent['breadth_pct']}% | Regimes {sent['trend_count']}T / {sent['range_count']}R",
            f"Nieuws-risico's: {', '.join(news.get('coin_risk') or ['geen'])} | Macro risk-off: {news.get('macro_risk_off')}",
            f"Gesloten trades ({len(closed)}, CVaR-95% {cvar_live:+.2f} EUR): per exit = {json.dumps(by_reason)} | per regime = {json.dumps(by_regime)}" if cvar_live is not None else f"Gesloten trades ({len(closed)}): per exit = {json.dumps(by_reason)} | per regime = {json.dumps(by_regime)}",
            f"Munten beste/slechtste: {json.dumps({'best': best_coins, 'worst': worst_coins})}",
            f"Top filterredenen: {json.dumps(top_filters)}",
            f"Idea Factory totaal getest: {factory.get('total_tested', 0)} | Beste: {best_label}",
            f"Kandidaten die de poort haalden: {sum(1 for c in candidates if c['gate_passed'])}/{len(candidates)} | hold-out-looks: {report_dict['validation']['holdout_looks']}",
            "Verbeterpunten voor volgende iteratie:",
        ] + [f"- {s}" for s in suggestions]

        return {
            "report": report_dict,
            "text": "\n".join(lines),
        }

    # ------------------------------------------------------------------ strategiewissel (champion/challenger)
    def _activate(self, version):
        with self.lock, self._conn() as c:
            c.execute("UPDATE strategies SET status='retired' WHERE status='active'")
            c.execute("UPDATE strategies SET status='active', approved_at=? WHERE version=?", (now_iso(), int(version)))
        self._set("last_switch_ts", time.time())
        self._mark_degrade_baseline()
        self._set("entries_paused", "0")

    def _pick_switch_target(self, version, use_best_candidate):
        with self._conn() as c:
            if use_best_candidate or version is None:
                rows = c.execute("SELECT version, score, backtest FROM strategies WHERE status='candidate'").fetchall()
                if not rows:
                    raise ValueError("Geen kandidaat-strategie gevonden om naar te schakelen")
                best_key, best_ver = None, None
                for r in rows:
                    try:
                        g = (json.loads(r["backtest"] or "{}") or {}).get("gate") or {}
                    except Exception:
                        g = {}
                    key = (1 if g.get("passed") else 0, float(r["score"] or -999.0))
                    if best_key is None or key > best_key:
                        best_key, best_ver = key, r["version"]
                return int(best_ver)
            exists = c.execute("SELECT version FROM strategies WHERE version=?", (int(version),)).fetchone()
            if not exists:
                raise ValueError(f"Strategieversie v{version} bestaat niet")
            return int(version)

    def _fresh_gate(self, version):
        with self._conn() as c:
            row = c.execute("SELECT params, backtest FROM strategies WHERE version=?", (int(version),)).fetchone()
        params = sanitize_params(json.loads(row["params"]))
        if not is_v2(params):
            raise ValueError("Alleen V2-strategieën kunnen via de validatiepoort worden geactiveerd (gebruik force om te forceren)")
        try:
            gate = (json.loads(row["backtest"] or "{}") or {}).get("gate")
        except Exception:
            gate = None
        stale = (not gate) or ((time.time() - float(gate.get("validated_ts") or 0)) / 3600.0 > self.gate["max_age_h"])
        if stale:
            gate = self.validate_candidate(params, fail_fast=False)
            self._store_gate(version, gate)
        if not gate.get("passed"):
            raise ValueError("Validatiepoort niet gehaald: " + "; ".join((gate.get("reasons") or [])[:4]))
        return params

    def _check_edge_vs_active(self, params):
        _, cur = self.active_strategy()
        if not is_v2(cur):
            return
        bundle = self._backtest_bundle()
        pm = bundle["pm"]
        z = self._zones(pm)
        act = self._sim(pm, cur, z["t0"], z["hs"])
        cand = self._sim(pm, params, z["t0"], z["hs"])
        if cand["net_pnl_pct"] < act["net_pnl_pct"] + self.gate["min_edge_pct"]:
            raise ValueError(
                f"Kandidaat is pre-holdout niet beter dan de actieve strategie "
                f"({cand['net_pnl_pct']:+.2f}% vs {act['net_pnl_pct']:+.2f}%)"
            )

    def switch_strategy(self, version=None, use_best_candidate=False, force=False):
        target = self._pick_switch_target(version, use_best_candidate)
        if not force:
            last = float(self._get("last_switch_ts", "0") or 0)
            if last and (time.time() - last) < self.switch_cooldown_h * 3600:
                left = self.switch_cooldown_h - (time.time() - last) / 3600.0
                raise ValueError(f"Wisselcooldown actief: nog {left:.1f} uur (SWITCH_COOLDOWN_H={self.switch_cooldown_h:g})")
            params = self._fresh_gate(target)
            self._check_edge_vs_active(params)
        self._activate(target)
        self._say(f"Strategie geschakeld naar v{target}{' (geforceerd)' if force else ''}")
        self.notify("switch", "SYSTEM", f"Strategie -> v{target}", f"Actieve strategie is nu v{target}", cooldown_sec=30)
        return {"active_version": int(target)}

    def approve(self, version):
        with self._conn() as c:
            r = c.execute("SELECT status, backtest FROM strategies WHERE version=?", (version,)).fetchone()
        if not r:
            return False
        try:
            g = (json.loads(r["backtest"] or "{}") or {}).get("gate") or {}
        except Exception:
            g = {}
        self._activate(version)
        self._say(f"Strategie v{version} handmatig goedgekeurd (validatiepoort: {'geslaagd' if g.get('passed') else 'NIET geslaagd/onbekend'})")
        return True

    def ensure_v2_candidate(self):
        with self._conn() as c:
            if c.execute("SELECT 1 FROM strategies WHERE label=?", (V2_LABEL,)).fetchone():
                return None
        bundle = self._backtest_bundle()
        bt = self.backtest_params(DEFAULT_PARAMS_V2, bundle=bundle)
        gate = self.validate_candidate(DEFAULT_PARAMS_V2, bundle=bundle, fail_fast=False)
        with self._conn() as c:
            if c.execute("SELECT 1 FROM strategies WHERE label=?", (V2_LABEL,)).fetchone():
                return None
        version = self._insert_strategy(
            bt["params"], "candidate", "builtin", bt["score"], {"candidate": bt, "gate": gate},
            "4H-trendfilter, ADX-regimes, circuitbreaker, breakeven-lock en ATR-trailing stop", V2_LABEL,
        )
        self._say(f"{V2_LABEL} kandidaat v{version} opgeslagen (poort: {'geslaagd' if gate['passed'] else 'niet geslaagd'})")
        return version

    # ------------------------------------------------------------------ AI-voorstellen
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
        except Exception as e:
            log_swallowed("ai.list_models", e)
        ordered = [m for m in preferred if m in found] + [m for m in found if m not in preferred]
        return ordered[:4] or preferred[:2]

    def _generate_single_ai_candidate(self, client, models, cur, seed_params, sent, news_ctx, factory_ctx, recent, focus_hint, bundle, base_bt):
        report_data = self.build_improvement_report()["report"]
        closed_summary = report_data["closed_trades_summary"]
        action_items = report_data["actionable_improvements"]
        prompt = (
            "You are a multi-lens quantitative & risk research agent (inspired by TradingAgents: Risk Analyst + Quant Researcher) "
            "for a multi-regime (ADX trend/range) 15-minute crypto strategy with a 4H trend filter, breakeven lock, ATR trailing stop, "
            "market sentiment and news sphere analytics. Keep engine unchanged.\n"
            "Step 1 (Risk Diagnosis): Identify what causes losses right now (e.g., hard stops vs trailing stops, weak regimes, choppy range entries, CVaR tail losses) "
            "and what early filter or stop/exit adjustment prevents those losses while surviving 2x fee/slippage stress.\n"
            "Step 2 (Quant Parameter Design): Propose a coherent parameter set within allowed ranges.\n"
            f"Focus instruction: {focus_hint}.\n"
            f"Active params (baseline): {json.dumps(cur)}. Leader params: {json.dumps(seed_params)}.\n"
            f"Market sentiment: {json.dumps({'fng_score': sent['fng_score'], 'fng_label': sent['fng_label'], 'breadth_pct': sent['breadth_pct'], 'trend_count': sent['trend_count'], 'range_count': sent['range_count']})}.\n"
            f"Closed trades summary: {json.dumps(closed_summary)}.\n"
            f"Actionable improvements: {json.dumps(action_items)}.\n"
            f"Idea factory top 3: {json.dumps([{k: v for k, v in r.items() if k != 'gate'} for r in factory_ctx.get('top_5', [])[:3]])}.\n"
            f"Catalyst role telemetry: {json.dumps(self.funnel_tracker.snapshot() if self.funnel_tracker else {})}.\n"
            f"Recent 15 closed trades: {json.dumps(recent)}.\n"
            f"Allowed ranges: {json.dumps({k: [v[0], v[1]] for k, v in PARAM_BOUNDS_V2.items()})}.\n"
            'Reply with JSON only: {"risk_diagnosis": "korte analyse van grootste verliesbron", "params": {...all keys...}, "rationale": "korte Nederlandse uitleg gekoppeld aan de cijfers"}.'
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
        p_raw = parsed.get("params", {}) if isinstance(parsed, dict) else {}
        params = sanitize_params({**(p_raw if isinstance(p_raw, dict) else {}), "engine": V2_ENGINE})
        if self._strategy_exists(params):
            return None
        bt = self.backtest_params(params, bundle=bundle)
        if bt["robust"]:
            gate = self.validate_candidate(params, bundle=bundle, fail_fast=True)
        else:
            oos = bt["out_of_sample"]
            ins = bt["in_sample"]
            rec = bt["recent_window"]
            why = (
                f"OOS {oos['net_pnl_pct']:+.2f}% ({oos['trades']}t, DD {oos['max_dd_pct']}%), "
                f"IS DD {ins['max_dd_pct']}%, Recent {rec['net_pnl_pct']:+.2f}%"
            )
            gate = {
                "passed": False,
                "reasons": [f"zoekfase niet robuust: {why}"],
                "validated_ts": time.time(),
                "validated_at": now_iso(),
            }
        status = "candidate" if gate["passed"] else "rejected"
        diag = str(parsed.get("risk_diagnosis", "")).strip()
        rat = str(parsed.get("rationale", "")).strip()
        full_rationale = f"[{diag}] {rat}" if diag else rat
        version = self._insert_strategy(
            params, status, used_model, bt["score"], {"candidate": bt, "baseline": base_bt, "gate": gate},
            full_rationale[:480], f"AI-{focus_hint.split(':')[0].strip()}",
        )
        self._say(
            f"AI kandidaat v{version} ({used_model}) {status}: zoek-OOS {bt['out_of_sample']['net_pnl_pct']:+.2f}%"
            + ("" if gate["passed"] else f" | {gate['reasons'][0]}")
        )
        return {"version": version, "status": status, "candidate": bt, "baseline": base_bt, "gate": {"passed": gate["passed"], "reasons": gate["reasons"][:4]}}

    def propose_ai_improvement(self, batch_count=None):
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            self._say("AI-voorstel fout: GEMINI_API_KEY ontbreekt")
            raise RuntimeError("GEMINI_API_KEY ontbreekt")
        try:
            from google import genai

            count = max(1, min(3, int(batch_count or self.auto_ai_batch_count)))
            _, cur = self.active_strategy()
            if not is_v2(cur):
                cur = dict(DEFAULT_PARAMS_V2)
            standings = self.get_tournament_standings()
            leader = standings[0] if standings else None
            seed_params = TOURNAMENT_BOTS[leader["id"]]["params"] if (leader and leader["id"] in TOURNAMENT_BOTS) else cur
            sent = self.get_sentiment_context()
            news_ctx = self.get_news_overview()
            factory_ctx = self.get_idea_factory_state()
            with self._conn() as c:
                recent = [
                    dict(r)
                    for r in c.execute(
                        "SELECT market,pnl_eur,reason,regime,fng_score,fng_label,breadth_pct,strategy_version "
                        "FROM trades WHERE status='closed' ORDER BY id DESC LIMIT 15"
                    )
                ]
            bundle = self._backtest_bundle()
            base_bt = self.backtest_params(cur, bundle=bundle)
            client = genai.Client(api_key=key)
            models = self._pick_models(client)
            hints = [
                "Stop-reductie & ruisfilter: voorkom vroege harde stops met ruimere atr_stop/atr_trail en strengere volume/ADX-selectie",
                "Extreme Fear Mean-Reversion: focus op kwalitatieve RANGE/BB-dips richting Bollinger-midden met realistische rsi_range_max en snelle break-even",
                "Kosten-efficiënte Trend & Exit: hogere winst per winnende trade (rsi_exit / trailing) zodat 2x fees worden verslagen",
            ]
            created = []
            for idx in range(count):
                res = self._generate_single_ai_candidate(
                    client, models, cur, seed_params, sent, news_ctx, factory_ctx, recent,
                    hints[idx % len(hints)], bundle, base_bt,
                )
                if res:
                    created.append(res)
            if not created:
                raise RuntimeError("AI gaf alleen duplicaten of niets bruikbaars terug")
            first = created[0]
            return {**first, "created_versions": [x["version"] for x in created], "batch": created}
        except Exception as e:
            self._say(f"AI-voorstel fout: {e}")
            raise

    # ------------------------------------------------------------------ status
    def _closed_stats(self):
        with self._conn() as c:
            r = c.execute(
                "SELECT COUNT(*) AS n, SUM(CASE WHEN pnl_eur > 0 THEN 1 ELSE 0 END) AS wins, "
                "COALESCE(SUM(pnl_eur), 0) AS pnl, COALESCE(SUM(CASE WHEN closed_at >= ? THEN pnl_eur END), 0) AS pnl_today "
                "FROM trades WHERE status='closed'",
                (today_str(),),
            ).fetchone()
        n = int(r["n"] or 0)
        return {
            "trades": n,
            "wins": int(r["wins"] or 0),
            "win_rate": round(int(r["wins"] or 0) / n * 100.0, 1) if n else None,
            "pnl_eur": round(float(r["pnl"] or 0.0), 2),
            "pnl_today_eur": round(float(r["pnl_today"] or 0.0), 2),
        }

    def status(self):
        if not self._news_last_fetch:
            try:
                self.refresh_news(force=True)
            except Exception as e:
                log_swallowed("status.news", e)
        prices = {m: s["price"] for m, s in self.last_signals.items() if "price" in s}
        eq = self.equity(prices)
        day_eq = self._sync_day_equity(eq)
        _, params = self.active_strategy()
        sent = self.get_sentiment_context()
        eff_rsi_exit = self._eff_rsi_exit(params, sent)
        open_trades_raw = self.open_trades()
        open_markets_now = [t["market"] for t in open_trades_raw]
        with self.lock:
            self._prune_stale_alerts_locked(open_markets_now)

        open_list = []
        for t in open_trades_raw:
            sig = self.last_signals.get(t["market"]) or {}
            cur_px = float(sig.get("price") or t["entry_price"])
            stop_px = float(t.get("stop_price") or t.get("stop") or 0.0)
            pnl_eur = cur_px * (1.0 - FEE) * float(t["qty"]) - self._trade_cost(t)
            cost = self._trade_cost(t)
            t["cur_price"] = cur_px
            t["cost_eur"] = round(cost, 2)
            t["pnl_eur_now"] = round(pnl_eur, 4)
            t["pnl_pct_now"] = round(pnl_eur / cost * 100.0, 2) if cost > 0 else 0.0
            t["stop_dist_pct"] = round((cur_px / stop_px - 1.0) * 100.0, 2) if stop_px > 0 else None
            sell_reasons = []
            if stop_px > 0 and cur_px <= stop_px * 1.004:
                sell_reasons.append(f"dicht bij/onder stop (€{stop_px:.4f})")
            if (sig.get("rsi") or 0) >= eff_rsi_exit:
                sell_reasons.append(f"RSI {sig.get('rsi')} >= {eff_rsi_exit:.1f}")
            if t.get("regime") == "RANGE" and sig.get("bbm") and cur_px >= float(sig["bbm"]) and cur_px >= float(t["entry_price"]) * (1 + float(params.get("be_lock_pct", 0.65)) / 100):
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
            strategies = [dict(r) for r in c.execute("SELECT * FROM strategies ORDER BY version DESC LIMIT 12")]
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
            "entries_paused": self._get("entries_paused") == "1",
            "recon_blocked": self._get("recon_blocked") == "1",
            "recon_blocked_reason": self._get("recon_blocked_reason", "") or "",
            "exchange_stops": bool(self.exchange_stops and self.mode == "live"),
            "swallowed_errors": dict(SWALLOWED),
            "max_daily_loss_pct": self.max_daily_loss,
            "open_trades": open_list,
            "closed_trades": closed,
            "closed_pnl_eur": round(total_pnl, 2),
            "signals": self.last_signals,
            "sentiment": sent,
            "news": self.get_news_overview(),
            "idea_factory": self.get_idea_factory_state(),
            "evolution": self.get_evolution_state(),
            "improvement_report": self.build_improvement_report(),
            "validation": self.get_validation_state(),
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
            "markets": self.known_markets(),
            "excluded": sorted(self.excluded),
            "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
            "api_health": RATE_GUARD.state(),
            "max_positions": self.max_positions,
            "catalyst_funnel": self.funnel_tracker.snapshot() if self.funnel_tracker is not None else None,
            "scan_interval_sec": self.scan_interval,
            "closed_stats": self._closed_stats(),
            "log": self._recent_logs(),
            "friday_proposals": self.friday_desk.list_proposals("pending") if getattr(self, "friday_desk", None) and hasattr(self.friday_desk, "list_proposals") else [],
            "scan_log": getattr(self, "scan_log", []),
            "reconciliation": self._reconcile_state_locked(prices),
            "engine": V2_ENGINE if is_v2(params) else "legacy",
        }
