"""Signaalmodules v2 (100x upgrade): gecachte, deterministische instapstemming.

Enige bron van waarheid voor backtest-simulator, live-analyse en toernooi-bots.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import numpy as np

MODULE_COLS = ["hh24", "hh72", "roc48", "rs48", "bbw_r1", "bbu", "rsi_fast", "ibs"]
I_HH24, I_HH72, I_ROC48, I_RS48, I_BBW, I_BBU, I_RSI2, I_IBS = range(8)

MODULE_SENTINEL = {
    "hh24": 1e18,
    "hh72": 1e18,
    "roc48": 0.0,
    "rs48": 0.0,
    "bbw_r1": 99.0,
    "bbu": 1e18,
    "rsi_fast": 50.0,
    "ibs": 0.5,
}

MODULES = ("brk", "mom", "sqz", "rev")
FLAG_GENES = ("w_classic", "w_brk", "w_mom", "w_sqz", "w_rev")
FAMILY = {"klassiek": None, "brk": "TREND", "mom": "TREND", "sqz": "TREND", "rev": "RANGE"}

MODULE_DEFAULTS: Dict[str, Any] = {
    "w_classic": 1, "w_brk": 0, "w_mom": 0, "w_sqz": 0, "w_rev": 0, "vote_min": 1,
    "brk_win": 0, "brk_vol": 1.4, "brk_adx": 18.0,
    "mom_roc": 3.0, "mom_rs": 1.0, "mom_rsi_max": 72.0,
    "sqz_ratio": 1.25, "sqz_vol": 1.3,
    "rev_rsi2": 10.0, "rev_ibs": 0.20, "rev_below": 1.0,
}

MODULE_BOUNDS: Dict[str, Tuple[float, float, type]] = {
    "w_classic": (0, 1, int), "w_brk": (0, 1, int), "w_mom": (0, 1, int), "w_sqz": (0, 1, int), "w_rev": (0, 1, int),
    "vote_min": (1, 3, int),
    "brk_win": (0, 1, int), "brk_vol": (1.0, 3.0, float), "brk_adx": (12.0, 30.0, float),
    "mom_roc": (1.5, 9.0, float), "mom_rs": (0.0, 4.0, float), "mom_rsi_max": (60.0, 80.0, float),
    "sqz_ratio": (1.05, 1.6, float), "sqz_vol": (1.0, 2.5, float),
    "rev_rsi2": (3.0, 25.0, float), "rev_ibs": (0.05, 0.35, float), "rev_below": (0.3, 3.0, float),
}

MODULE_PARAMS = {
    "brk": ("brk_win", "brk_vol", "brk_adx"),
    "mom": ("mom_roc", "mom_rs", "mom_rsi_max"),
    "sqz": ("sqz_ratio", "sqz_vol"),
    "rev": ("rev_rsi2", "rev_ibs", "rev_below"),
}

_COMPILED_CACHE: Dict[Tuple[Any, ...], Callable] = {}
_CACHE_MAX = 2048


def _safe_float(val: Any, default: float) -> float:
    try:
        out = float(val)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def add_module_columns(df, btc_roc48=None):
    """Voegt hh24, hh72, roc48, rs48 en bbw_r1 toe zonder look-ahead."""
    high = df["high"].astype("float64")
    close = df["close"].astype("float64")
    df["hh24"] = high.rolling(24, min_periods=24).max().shift(1)
    df["hh72"] = high.rolling(72, min_periods=72).max().shift(1)
    roc48 = (close / close.shift(48).replace(0.0, np.nan) - 1.0) * 100.0
    df["roc48"] = roc48
    if btc_roc48 is not None:
        df["rs48"] = roc48 - np.asarray(btc_roc48, dtype="float64")
    else:
        df["rs48"] = roc48
    bbu = df["bbu"].astype("float64")
    bbl = df["bbl"].astype("float64")
    bbm = df["bbm"].astype("float64").replace(0.0, np.nan)
    bbw = (bbu - bbl) / bbm * 100.0
    min_bbw = bbw.rolling(60, min_periods=10).min().replace(0.0, np.nan)
    ratio = bbw / min_bbw
    df["bbw_r1"] = ratio.shift(1)
    return df


def fill_module_sentinels(df):
    for col, val in MODULE_SENTINEL.items():
        if col in df.columns:
            df[col] = df[col].fillna(val)
    return df


def on(p: Dict[str, Any], key: str) -> bool:
    return _safe_float(p.get(key, MODULE_DEFAULTS.get(key, 0)), 0.0) >= 0.5


def enabled_voters(p: Dict[str, Any]) -> List[str]:
    out = []
    if on(p, "w_classic"):
        out.append("klassiek")
    for m in MODULES:
        if on(p, f"w_{m}"):
            out.append(m)
    return out


def uses_modules(p: Dict[str, Any]) -> bool:
    return (not on(p, "w_classic")) or any(on(p, f"w_{m}") for m in MODULES)


def repair_module_genes(p: Dict[str, Any]) -> Dict[str, Any]:
    for k in FLAG_GENES:
        p[k] = 1 if on(p, k) else 0
    if not enabled_voters(p):
        p["w_classic"] = 1
    n = len(enabled_voters(p))
    vm = int(round(_safe_float(p.get("vote_min", 1), 1.0)))
    p["vote_min"] = max(1, min(vm, n))
    return p


def canonical(p: Dict[str, Any]) -> Dict[str, Any]:
    q = dict(p)
    for m in MODULES:
        if not on(q, f"w_{m}"):
            for k in MODULE_PARAMS[m]:
                q[k] = MODULE_DEFAULTS[k]
    return repair_module_genes(q)


def species(p: Dict[str, Any]) -> str:
    v = enabled_voters(p)
    name = "+".join(v) if v else "klassiek"
    vm = int(round(_safe_float(p.get("vote_min", 1), 1.0)))
    return f"{name}@{vm}" if (vm > 1 and len(v) > 1) else name


def _sig_key(p: Dict[str, Any]) -> Tuple[Any, ...]:
    keys = FLAG_GENES + ("vote_min", "brk_win", "brk_vol", "brk_adx", "mom_roc", "mom_rs", "mom_rsi_max",
                   "sqz_ratio", "sqz_vol", "rev_rsi2", "rev_ibs", "rev_below")
    return tuple(round(_safe_float(p.get(k, MODULE_DEFAULTS[k]), MODULE_DEFAULTS[k]), 6) for k in keys)


def compile_entry(p: Dict[str, Any]):
    key = _sig_key(p)
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached

    voters = enabled_voters(p)
    classic_on = "klassiek" in voters
    need = max(1, min(int(round(_safe_float(p.get("vote_min", 1), 1.0))), max(1, len(voters))))
    use_brk, use_mom, use_sqz, use_rev = (on(p, f"w_{m}") for m in MODULES)
    brk72 = on(p, "brk_win")
    brk_vol = _safe_float(p.get("brk_vol", MODULE_DEFAULTS["brk_vol"]), 1.4)
    brk_adx = _safe_float(p.get("brk_adx", MODULE_DEFAULTS["brk_adx"]), 18.0)
    mom_roc = _safe_float(p.get("mom_roc", MODULE_DEFAULTS["mom_roc"]), 3.0)
    mom_rs = _safe_float(p.get("mom_rs", MODULE_DEFAULTS["mom_rs"]), 1.0)
    mom_rsi = _safe_float(p.get("mom_rsi_max", MODULE_DEFAULTS["mom_rsi_max"]), 72.0)
    sqz_ratio = _safe_float(p.get("sqz_ratio", MODULE_DEFAULTS["sqz_ratio"]), 1.25)
    sqz_vol = _safe_float(p.get("sqz_vol", MODULE_DEFAULTS["sqz_vol"]), 1.3)
    rev_rsi2 = _safe_float(p.get("rev_rsi2", MODULE_DEFAULTS["rev_rsi2"]), 10.0)
    rev_ibs = _safe_float(p.get("rev_ibs", MODULE_DEFAULTS["rev_ibs"]), 0.20)
    rev_below = 1.0 - _safe_float(p.get("rev_below", MODULE_DEFAULTS["rev_below"]), 1.0) / 100.0

    def fn(classic_reg, classic_ok, close, adx, rsi, vol_ratio, bbm, ema20, mv):
        n = 0
        first = None
        tags = []
        if classic_on and classic_ok:
            n += 1
            first = classic_reg
            tags.append("klassiek")
        if use_brk and close > (mv[I_HH72] if brk72 else mv[I_HH24]) and vol_ratio >= brk_vol and adx >= brk_adx and rsi <= 80.0:
            n += 1
            first = first or "TREND"
            tags.append("brk")
        if use_mom and mv[I_ROC48] >= mom_roc and mv[I_RS48] >= mom_rs and rsi <= mom_rsi and close > ema20:
            n += 1
            first = first or "TREND"
            tags.append("mom")
        if use_sqz and mv[I_BBW] <= sqz_ratio and close > mv[I_BBU] and vol_ratio >= sqz_vol:
            n += 1
            first = first or "TREND"
            tags.append("sqz")
        if use_rev and mv[I_RSI2] <= rev_rsi2 and mv[I_IBS] <= rev_ibs and bbm > 0 and close <= bbm * rev_below:
            n += 1
            first = first or "RANGE"
            tags.append("rev")
        if n >= need:
            return first, True, "+".join(tags)
        return classic_reg, False, ""

    if len(_COMPILED_CACHE) >= _CACHE_MAX:
        _COMPILED_CACHE.clear()
    _COMPILED_CACHE[key] = fn
    return fn


def vote_entry(p, classic_reg, classic_ok, close, adx, rsi, vol_ratio, bbm, ema20, mv, uptrend=True, breaker=False):
    if not enabled_voters(p):
        return classic_reg, bool(classic_ok), "klassiek"
    if breaker or not uptrend:
        return classic_reg, False, ""
    return compile_entry(p)(classic_reg, classic_ok, close, adx, rsi, vol_ratio, bbm, ema20, mv)
