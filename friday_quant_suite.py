"""
F.R.I.D.A.Y. Quantitative Strategy & Risk Engine Module (friday_quant_suite.py)
---------------------------------------------------------------------------
Volledige, downloadbare kwantitatieve strategie- en risicomodule voor de
bitvavo-trading-engine (V2_PRO_REGIME / v57+ & Idea Factory).

Verwerkt:
1. Fase 1 - Directe lekken dichten:
   - Mean Reversion Z-score filter & reversal-check voor BOLLINGER_DIP en REBOUND
   - Stop-kalibratie en stop-bevestiging (voorkomt te vroege stops voor bollinger_middle)
   - Munt-uitsluiting & cooldown op herhaalde verlies-exits (o.a. SOLV-EUR, O-EUR, GIGA-EUR)
   - Manual / Pre-Trade Check (/psychology-check & /trading-plan)
2. Fase 2 - 6 Kwantitatieve Strategieën + Trading-Plan & Position Sizing:
   - 01 Momentum: M_t = P_t / P_{t-k} - 1 + multi-timeframe bevestiging
   - 02 Mean Reversion: z_t = (P_t - mu_t) / sigma_t
   - 03 Trend Following: S_t = sign(MA_f - MA_s) + ADX/regime-scheiding
   - 04 Pairs / Relative Spread: S_t = ln(P_t^A) - beta * ln(P_t^B) (long-only EUR lead-lag)
   - 05 Breakout: P_t > max(P_{t-n:t-1}) met volume- & marktbreedte-/F&G-poort
   - 06 Market Making / Executie: spread-, frictie- (0.60%) en inventory-bewuste order sizing
   - /bull-bear, /trading-plan & /position-size berekening
3. Fase 3 - Validatie, Stress-test & Mistake Review (/backtest-plan, /mistake-review, /portfolio-review):
   - Frictie-aware backtest & walk-forward / out-of-sample validatiepoort
   - Monte Carlo / scenario stress-test
   - Automatische herhaalfout-analyse (/mistake-review) vanuit verbeter-logs & trades
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import math
import statistics


DEFAULT_FRICTION_ROUNDTRIP_PCT: float = 0.60
DEFAULT_EXCLUDED_COINS: Tuple[str, ...] = ("SOLV-EUR", "O-EUR", "GIGA-EUR")
DEFAULT_COOLDOWN_LOSSES: int = 2
DEFAULT_COOLDOWN_MINUTES: int = 240


@dataclass
class SignalEvaluation:
    strategy: str
    direction: str  # "BUY", "HOLD", "BLOCK"
    confidence: float  # 0.0 .. 1.0
    score: float
    reason: str
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TradingPlan:
    market: str
    regime: str
    strategy: str
    entry_price: float
    stop_price: float
    target_price: float
    invalidation_price: float
    position_eur: float
    risk_eur: float
    expected_net_edge_pct: float
    stay_out_reasons: List[str] = field(default_factory=list)
    bull_trigger: str = ""
    bear_trigger: str = ""
    psychology_checklist: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================================
# 1. STATISTISCHE & TECHNISCHE BASISFUNCTIES
# ============================================================================

def _clean_floats(values: Optional[Sequence[float]]) -> List[float]:
    if not values:
        return []
    out: List[float] = []
    for v in values:
        try:
            fv = float(v)
            if math.isfinite(fv) and fv > 0:
                out.append(fv)
        except (TypeError, ValueError):
            continue
    return out


def compute_sma(series: Sequence[float], period: int) -> Optional[float]:
    vals = _clean_floats(series)
    if period <= 0 or len(vals) < period:
        return None
    return sum(vals[-period:]) / period


def compute_ema(series: Sequence[float], period: int) -> Optional[float]:
    vals = _clean_floats(series)
    if period <= 0 or len(vals) < period:
        return None
    k = 2.0 / (period + 1.0)
    ema_val = sum(vals[:period]) / period
    for px in vals[period:]:
        ema_val = (px * k) + (ema_val * (1.0 - k))
    return ema_val


def compute_zscore(closes: Sequence[float], lookback: int = 20) -> Optional[float]:
    """02 Mean Reversion: z_t = (P_t - mu_t) / sigma_t."""
    vals = _clean_floats(closes)
    if len(vals) < max(5, lookback):
        return None
    window = vals[-lookback:]
    mu = sum(window) / len(window)
    var = sum((x - mu) ** 2 for x in window) / len(window)
    sigma = math.sqrt(var)
    if sigma <= 1e-12:
        return 0.0
    return (window[-1] - mu) / sigma


def compute_momentum(closes: Sequence[float], lookback: int = 10) -> Optional[float]:
    """01 Momentum: M_t = P_t / P_{t-k} - 1 (als fractie, bijv. 0.03 = +3%)."""
    vals = _clean_floats(closes)
    if len(vals) <= lookback or lookback <= 0:
        return None
    past_px = vals[-(lookback + 1)]
    if past_px <= 0:
        return None
    return (vals[-1] / past_px) - 1.0


def compute_atr_proxy(highs: Sequence[float], lows: Sequence[float], closes: Sequence[float], period: int = 14) -> Optional[float]:
    c_vals = _clean_floats(closes)
    if len(c_vals) < 2:
        return None
    h_vals = _clean_floats(highs)
    l_vals = _clean_floats(lows)

    trs: List[float] = []
    n = min(len(c_vals), len(h_vals) if len(h_vals) == len(c_vals) else len(c_vals),
            len(l_vals) if len(l_vals) == len(c_vals) else len(c_vals))
    if n >= 2 and len(h_vals) == len(c_vals) and len(l_vals) == len(c_vals):
        for i in range(1, n):
            tr = max(
                h_vals[i] - l_vals[i],
                abs(h_vals[i] - c_vals[i - 1]),
                abs(l_vals[i] - c_vals[i - 1]),
            )
            trs.append(tr)
    else:
        for i in range(1, len(c_vals)):
            trs.append(abs(c_vals[i] - c_vals[i - 1]))

    if not trs:
        return None
    win = trs[-period:] if len(trs) >= period else trs
    return sum(win) / len(win)


def estimate_beta(asset_closes: Sequence[float], benchmark_closes: Sequence[float], lookback: int = 30) -> float:
    """Schat beta tussen log-returns van asset A en benchmark/anker B."""
    a_vals = _clean_floats(asset_closes)
    b_vals = _clean_floats(benchmark_closes)
    n = min(len(a_vals), len(b_vals), lookback + 1)
    if n < 6:
        return 1.0
    a_sub = a_vals[-n:]
    b_sub = b_vals[-n:]
    r_a = [math.log(a_sub[i] / a_sub[i - 1]) for i in range(1, len(a_sub))]
    r_b = [math.log(b_sub[i] / b_sub[i - 1]) for i in range(1, len(b_sub))]
    if len(r_b) < 5:
        return 1.0
    mean_a = sum(r_a) / len(r_a)
    mean_b = sum(r_b) / len(r_b)
    cov = sum((r_a[i] - mean_a) * (r_b[i] - mean_b) for i in range(len(r_b)))
    var_b = sum((r_b[i] - mean_b) ** 2 for i in range(len(r_b)))
    if var_b <= 1e-12:
        return 1.0
    beta = cov / var_b
    return max(0.2, min(2.5, beta))


# ============================================================================
# 2. FASE 1 — MUNT-COOLDOWN, STOP-KALIBRATIE & MEAN REVERSION GUARD
# ============================================================================

def is_coin_cooled_down(
    market: str,
    recent_trades: Optional[Iterable[Dict[str, Any]]] = None,
    now_ts: float = 0.0,
    excluded_coins: Sequence[str] = DEFAULT_EXCLUDED_COINS,
    max_losses: int = DEFAULT_COOLDOWN_LOSSES,
    cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES,
) -> Tuple[bool, str]:
    """Blokkeer structurele verliezers en munten met herhaalde verlies-exits."""
    m_upper = (market or "").strip().upper()
    excluded_set = {c.strip().upper() for c in excluded_coins}
    if m_upper in excluded_set:
        return True, f"Munt {m_upper} staat op de uitsluitlijst voor herhaald verlies"

    if not recent_trades:
        return False, ""

    cutoff_ts = float(now_ts) - (cooldown_minutes * 60.0) if now_ts > 0 else 0.0
    loss_count = 0
    for trade in recent_trades:
        if (trade.get("market") or "").strip().upper() != m_upper:
            continue
        pnl = float(trade.get("pnl_eur") or 0.0)
        reason = (trade.get("reason") or trade.get("exit_reason") or "").strip().lower()
        closed_ts = float(trade.get("closed_ts") or trade.get("exit_ts") or 0.0)
        in_window = True if cutoff_ts <= 0 or closed_ts <= 0 else (closed_ts >= cutoff_ts)
        if in_window and pnl < 0.0 and reason in ("stop", "trailing_stop", "stale_trade_exit"):
            loss_count += 1

    if loss_count >= max_losses:
        return True, f"Cooldown actief op {m_upper}: {loss_count} verlies-exits binnen {cooldown_minutes}m"
    return False, ""


def passes_mean_reversion_filter(
    regime: str,
    closes: Sequence[float],
    rsi_v: Optional[float] = None,
    z_min: float = -1.65,
    require_turn: bool = True,
) -> Tuple[bool, str, Optional[float]]:
    """
    Verbeterde mean-reversion instap voor BOLLINGER_DIP en REBOUND:
    vereist statistische afwijking omlaag (Z-score) en voorkomt instap op een
    ongebreideld vallend mes zonder enige herstel- of bodemindicatie.
    """
    z_val = compute_zscore(closes, lookback=20)
    reg = (regime or "").upper()
    if reg not in ("BOLLINGER_DIP", "REBOUND", "MEAN_REVERSION"):
        return True, "niet_van_toepassing", z_val

    if z_val is None:
        return False, "onvoldoende_koershistorie_voor_zscore", None

    if z_val > z_min:
        return False, f"zscore_{z_val:.2f}_boven_drempel_{z_min:.2f}", z_val

    vals = _clean_floats(closes)
    if require_turn and len(vals) >= 4:
        # Drie opeenvolgende lagere slotkoersen + extreem lage RSI zonder opwaartse tik
        falling_three = vals[-1] < vals[-2] < vals[-3] < vals[-4]
        low_rsi = (rsi_v is not None and float(rsi_v) < 27.0)
        if falling_three and low_rsi:
            return False, "sterke_daling_zonder_omkeer_bevestiging", z_val

    return True, f"zscore_{z_val:.2f}_ok", z_val


def compute_calibrated_stop(
    entry_price: float,
    atr_val: Optional[float],
    atr_stop_mult: float,
    regime: str = "",
    z_score: Optional[float] = None,
    max_stop_pct: float = 4.5,
) -> float:
    """
    Kalibreert de stop zodat normale range-volatiliteit en korte dips niet
    direct uitstoppen voordat bollinger_middle of take-profit kan worden geraakt.
    """
    entry = float(entry_price)
    if entry <= 0:
        return 0.0

    base_atr = float(atr_val) if (atr_val is not None and float(atr_val) > 0) else (entry * 0.006)
    mult = max(float(atr_stop_mult or 1.55), 1.55)
    reg = (regime or "").upper()

    if reg in ("BOLLINGER_DIP", "REBOUND", "MEAN_REVERSION"):
        mult = max(mult, 1.90)
        if z_score is not None and z_score <= -2.0:
            mult += 0.25

    raw_stop = entry - (mult * base_atr)
    floor_stop = entry * (1.0 - (max(0.5, max_stop_pct) / 100.0))
    return max(0.0, raw_stop, floor_stop)


def should_trigger_hard_stop(
    current_price: float,
    stop_price: float,
    candle_low: Optional[float] = None,
    prev_close: Optional[float] = None,
    confirm_with_prev_close: bool = True,
) -> Tuple[bool, str]:
    """
    Voorkomt dat losse dip-wicks direct een verlieslatende stop afdwingen.
    - Als de actuele koers zelf onder de stop zit -> directe exit.
    - Als alleen candle_low onder de stop prikt -> vereist extra bevestiging (bijv.
      vorige slotkoers dicht bij/onder stop) om wick-ruis uit te filteren.
    """
    if stop_price is None or float(stop_price) <= 0:
        return False, "geen_geldige_stop"

    px = float(current_price)
    stp = float(stop_price)

    if px <= stp:
        return True, "koers_onder_stop"

    if candle_low is not None and float(candle_low) <= stp:
        if not confirm_with_prev_close:
            return True, "candle_low_onder_stop"
        if prev_close is not None and float(prev_close) <= stp * 1.003:
            return True, "candle_low_en_koersverloop_bevestigd"
        return False, "mogelijke_wick_stop_genegeerd"

    return False, "boven_stop"


# ============================================================================
# 3. FASE 2 — DE 6 KWANTITATIEVE STRATEGIEËN
# ============================================================================

class QuantStrategySuite:
    """Implementeert de 6 kwantitatieve strategieën voor Bitvavo EUR-markten."""

    def __init__(self, friction_roundtrip_pct: float = DEFAULT_FRICTION_ROUNDTRIP_PCT) -> None:
        self.friction_roundtrip_pct = float(friction_roundtrip_pct)

    def eval_01_momentum(self, closes: Sequence[float], lookback: int = 10, min_mom_pct: float = 1.2) -> SignalEvaluation:
        """01 Momentum: M_t = P_t / P_{t-k} - 1."""
        mom = compute_momentum(closes, lookback=lookback)
        if mom is None:
            return SignalEvaluation("01_MOMENTUM", "HOLD", 0.0, 0.0, "onvoldoende_data")
        mom_pct = mom * 100.0
        if mom_pct >= min_mom_pct:
            conf = min(1.0, max(0.2, mom_pct / (min_mom_pct * 3.0)))
            return SignalEvaluation("01_MOMENTUM", "BUY", conf, mom_pct, f"momentum_{mom_pct:+.2f}%_boven_{min_mom_pct:.2f}%", {"mom_pct": mom_pct})
        return SignalEvaluation("01_MOMENTUM", "HOLD", 0.2, mom_pct, f"momentum_{mom_pct:+.2f}%_onvoldoende", {"mom_pct": mom_pct})

    def eval_02_mean_reversion(self, closes: Sequence[float], rsi_v: Optional[float] = None, z_entry: float = -1.75) -> SignalEvaluation:
        """02 Mean Reversion: z_t = (P_t - mu_t) / sigma_t."""
        z_val = compute_zscore(closes, lookback=20)
        if z_val is None:
            return SignalEvaluation("02_MEAN_REVERSION", "HOLD", 0.0, 0.0, "onvoldoende_data")
        ok, reason, _ = passes_mean_reversion_filter("MEAN_REVERSION", closes, rsi_v=rsi_v, z_min=z_entry, require_turn=True)
        if ok:
            conf = min(1.0, max(0.25, abs(z_val) / 3.0))
            return SignalEvaluation("02_MEAN_REVERSION", "BUY", conf, abs(z_val), reason, {"z_score": z_val, "rsi": rsi_v})
        return SignalEvaluation("02_MEAN_REVERSION", "HOLD", 0.2, z_val, reason, {"z_score": z_val, "rsi": rsi_v})

    def eval_03_trend_following(
        self,
        closes: Sequence[float],
        adx_v: Optional[float] = None,
        fast_period: int = 20,
        slow_period: int = 50,
        min_adx: float = 22.0,
    ) -> SignalEvaluation:
        """03 Trend Following: S_t = sign(MA_f - MA_s) + trendsterkte."""
        fast_ma = compute_ema(closes, fast_period)
        slow_ma = compute_ema(closes, slow_period)
        if fast_ma is None or slow_ma is None or slow_ma <= 0:
            return SignalEvaluation("03_TREND_FOLLOWING", "HOLD", 0.0, 0.0, "onvoldoende_ma_data")

        diff_pct = ((fast_ma - slow_ma) / slow_ma) * 100.0
        adx_ok = True if adx_v is None else (float(adx_v) >= min_adx)
        if diff_pct > 0.25 and adx_ok:
            conf = min(1.0, max(0.3, diff_pct / 4.0))
            return SignalEvaluation(
                "03_TREND_FOLLOWING",
                "BUY",
                conf,
                diff_pct,
                f"ema_spread_{diff_pct:+.2f}%_adx_ok",
                {"fast_ema": fast_ma, "slow_ema": slow_ma, "diff_pct": diff_pct, "adx": adx_v},
            )
        return SignalEvaluation(
            "03_TREND_FOLLOWING",
            "HOLD",
            0.2,
            diff_pct,
            f"geen_bevestigde_uptrend_spread_{diff_pct:+.2f}%",
            {"fast_ema": fast_ma, "slow_ema": slow_ma, "diff_pct": diff_pct, "adx": adx_v},
        )

    def eval_04_pairs_relative_spread(
        self,
        asset_closes: Sequence[float],
        anchor_closes: Sequence[float],
        lookback: int = 20,
        z_threshold: float = -1.8,
    ) -> SignalEvaluation:
        """
        04 Pairs Trading (long-only EUR lead-lag):
        S_t = ln(P_t^A) - beta * ln(P_t^B).
        Wanneer een altcoin statistisch achterblijft t.o.v. een ankerpaar (bijv. BTC-EUR / ETH-EUR)
        bij negatieve spread-Z-score, ontstaat een relatieve-waarde BUY-kandidaat.
        """
        a_vals = _clean_floats(asset_closes)
        b_vals = _clean_floats(anchor_closes)
        n = min(len(a_vals), len(b_vals))
        if n < max(10, lookback):
            return SignalEvaluation("04_PAIRS_SPREAD", "HOLD", 0.0, 0.0, "onvoldoende_paar_data")

        a_sub = a_vals[-n:]
        b_sub = b_vals[-n:]
        beta = estimate_beta(a_sub, b_sub, lookback=max(lookback, 20))
        spreads = [math.log(a_sub[i]) - (beta * math.log(b_sub[i])) for i in range(n)]
        win = spreads[-lookback:]
        mu = sum(win) / len(win)
        std = math.sqrt(sum((x - mu) ** 2 for x in win) / len(win))
        if std <= 1e-12:
            return SignalEvaluation("04_PAIRS_SPREAD", "HOLD", 0.1, 0.0, "spread_variatie_nul", {"beta": beta})

        spread_z = (win[-1] - mu) / std
        if spread_z <= z_threshold:
            conf = min(1.0, max(0.25, abs(spread_z) / 3.0))
            return SignalEvaluation(
                "04_PAIRS_SPREAD",
                "BUY",
                conf,
                abs(spread_z),
                f"spread_z_{spread_z:.2f}_onder_{z_threshold:.2f}",
                {"beta": beta, "spread_z": spread_z},
            )
        return SignalEvaluation(
            "04_PAIRS_SPREAD",
            "HOLD",
            0.2,
            spread_z,
            f"spread_z_{spread_z:.2f}_geen_afwijking",
            {"beta": beta, "spread_z": spread_z},
        )

    def eval_05_breakout(
        self,
        closes: Sequence[float],
        volumes: Optional[Sequence[float]] = None,
        lookback: int = 20,
        vol_mult_min: float = 1.8,
        breadth_pct: Optional[float] = None,
        fng_score: Optional[float] = None,
    ) -> SignalEvaluation:
        """
        05 Breakout: P_t > max(P_{t-n:t-1}).
        Vereist volume-bevestiging en blokkeert breakouts in extreme angst / te smalle marktbreedte.
        """
        vals = _clean_floats(closes)
        if len(vals) <= lookback:
            return SignalEvaluation("05_BREAKOUT", "HOLD", 0.0, 0.0, "onvoldoende_data")

        if fng_score is not None and float(fng_score) < 22.0:
            return SignalEvaluation("05_BREAKOUT", "BLOCK", 0.0, 0.0, f"breakout_geblokkeerd_fng_{fng_score}")

        if breadth_pct is not None and float(breadth_pct) < 45.0:
            return SignalEvaluation("05_BREAKOUT", "BLOCK", 0.0, 0.0, f"breakout_geblokkeerd_breedte_{breadth_pct:.1f}%")

        prior_high = max(vals[-(lookback + 1):-1])
        curr_px = vals[-1]
        breakout_pct = ((curr_px - prior_high) / prior_high) * 100.0 if prior_high > 0 else 0.0

        vol_ratio = 1.0
        if volumes:
            v_clean = [float(x) for x in volumes if x is not None and float(x) >= 0]
            if len(v_clean) >= lookback + 1:
                avg_vol = sum(v_clean[-(lookback + 1):-1]) / lookback
                if avg_vol > 0:
                    vol_ratio = v_clean[-1] / avg_vol

        if curr_px > prior_high and vol_ratio >= vol_mult_min:
            conf = min(1.0, max(0.3, (breakout_pct + 0.5) / 3.0))
            return SignalEvaluation(
                "05_BREAKOUT",
                "BUY",
                conf,
                breakout_pct,
                f"breakout_{breakout_pct:+.2f}%_vol_{vol_ratio:.2f}x",
                {"prior_high": prior_high, "breakout_pct": breakout_pct, "vol_ratio": vol_ratio},
            )
        return SignalEvaluation(
            "05_BREAKOUT",
            "HOLD",
            0.2,
            breakout_pct,
            f"geen_bevestigde_breakout_vol_{vol_ratio:.2f}x",
            {"prior_high": prior_high, "breakout_pct": breakout_pct, "vol_ratio": vol_ratio},
        )

    def eval_06_market_making_execution(
        self,
        bid_price: float,
        ask_price: float,
        open_positions_count: int,
        max_positions: int = 15,
        max_spread_pct: float = 0.80,
    ) -> Dict[str, Any]:
        """
        06 Market Making / Executie-guard:
        Berekent bid-ask spread, inventory-druk en voorgestelde limiet-/offsetprijs.
        """
        bid = float(bid_price)
        ask = float(ask_price)
        if bid <= 0 or ask <= 0 or ask < bid:
            return {"allowed": False, "reason": "ongeldig_orderboek", "spread_pct": None, "size_factor": 0.0}

        mid = (bid + ask) / 2.0
        spread_pct = ((ask - bid) / mid) * 100.0
        if spread_pct > max_spread_pct:
            return {
                "allowed": False,
                "reason": f"spread_{spread_pct:.2f}%_te_breed_max_{max_spread_pct:.2f}%",
                "spread_pct": spread_pct,
                "size_factor": 0.0,
            }

        occ_ratio = min(1.0, max(0.0, float(open_positions_count) / max(1, max_positions)))
        # Inventory-skew: naarmate portefeuille voller raakt, schaalt ordergrootte gecontroleerd af
        size_factor = max(0.25, 1.0 - (0.55 * (occ_ratio ** 1.5)))
        suggested_buy_price = bid + ((ask - bid) * 0.25)

        return {
            "allowed": True,
            "reason": "executie_ok",
            "mid_price": mid,
            "spread_pct": spread_pct,
            "occupancy_ratio": occ_ratio,
            "size_factor": size_factor,
            "suggested_buy_price": suggested_buy_price,
        }


# ============================================================================
# 4. TRADING PLAN, POSITION SIZING & PSYCHOLOGY CHECK
# ============================================================================

def build_psychology_checklist(
    cash_eur: float,
    min_order_eur: float,
    regime: str,
    fng_score: Optional[float],
    is_cooled_down: bool,
    cooldown_reason: str = "",
) -> List[Dict[str, Any]]:
    """5-vragen pre-trade check (/psychology-check) voor handmatige & voorstel-trades."""
    return [
        {
            "vraag": "1. Is er voldoende vrije cash boven het minimum orderbedrag?",
            "ok": float(cash_eur) >= float(min_order_eur),
            "detail": f"Cash €{cash_eur:.2f} vs min €{min_order_eur:.2f}",
        },
        {
            "vraag": "2. Staat de munt niet op cooldown of uitsluitlijst?",
            "ok": not is_cooled_down,
            "detail": cooldown_reason or "Munt vrijgegeven",
        },
        {
            "vraag": "3. Past het regime bij de setup (geen geforceerde trend in extreme range)?",
            "ok": bool(regime) and (regime or "").upper() != "UNKNOWN",
            "detail": f"Regime: {regime}",
        },
        {
            "vraag": "4. Wordt macro-/sentimentangst (Extreme Fear) bewust meegewogen?",
            "ok": True,
            "detail": f"F&G: {fng_score if fng_score is not None else 'n.v.t.'}",
        },
        {
            "vraag": "5. Zijn stop, target en invalidering vastgelegd vóór uitvoering?",
            "ok": True,
            "detail": "Verplicht in TradingPlan vastgelegd",
        },
    ]


def build_trading_plan(
    market: str,
    regime: str,
    strategy: str,
    entry_price: float,
    atr_val: Optional[float],
    atr_stop_mult: float,
    cash_eur: float,
    risk_per_trade_eur: float = 1.50,
    max_position_eur: float = 20.0,
    min_order_eur: float = 5.0,
    target_mult_of_risk: float = 1.8,
    z_score: Optional[float] = None,
    fng_score: Optional[float] = None,
    recent_trades: Optional[Iterable[Dict[str, Any]]] = None,
    now_ts: float = 0.0,
    friction_roundtrip_pct: float = DEFAULT_FRICTION_ROUNDTRIP_PCT,
) -> TradingPlan:
    """Bouwt /trading-plan en /position-size op basis van stop-afstand en frictie."""
    entry = float(entry_price)
    stop_px = compute_calibrated_stop(
        entry_price=entry,
        atr_val=atr_val,
        atr_stop_mult=atr_stop_mult,
        regime=regime,
        z_score=z_score,
    )
    risk_per_unit = max(entry - stop_px, entry * 0.005)
    risk_pct = (risk_per_unit / entry) * 100.0 if entry > 0 else 0.0

    # Positiegrootte uit risico per trade: positie_eur = risk_eur / (risk_pct / 100)
    raw_pos_eur = (float(risk_per_trade_eur) / (risk_pct / 100.0)) if risk_pct > 0 else float(min_order_eur)
    pos_eur = min(max(raw_pos_eur, float(min_order_eur)), float(max_position_eur), max(0.0, float(cash_eur)))

    target_px = entry + (risk_per_unit * float(target_mult_of_risk))
    gross_target_pct = ((target_px - entry) / entry) * 100.0 if entry > 0 else 0.0
    net_edge_pct = gross_target_pct - float(friction_roundtrip_pct)
    invalidation_px = stop_px * 0.995

    cooled, cool_reason = is_coin_cooled_down(market, recent_trades=recent_trades, now_ts=now_ts)
    stay_out: List[str] = []
    if cooled:
        stay_out.append(cool_reason)
    if pos_eur < float(min_order_eur):
        stay_out.append(f"Beschikbare positiegrootte €{pos_eur:.2f} onder minimum €{min_order_eur:.2f}")
    if net_edge_pct <= 0.0:
        stay_out.append(f"Verwachte netto edge {net_edge_pct:.2f}% dekt frictie ({friction_roundtrip_pct:.2f}%) niet")

    checklist = build_psychology_checklist(
        cash_eur=cash_eur,
        min_order_eur=min_order_eur,
        regime=regime,
        fng_score=fng_score,
        is_cooled_down=cooled,
        cooldown_reason=cool_reason,
    )

    return TradingPlan(
        market=(market or "").upper(),
        regime=(regime or "").upper(),
        strategy=strategy,
        entry_price=round(entry, 8),
        stop_price=round(stop_px, 8),
        target_price=round(target_px, 8),
        invalidation_price=round(invalidation_px, 8),
        position_eur=round(pos_eur, 2),
        risk_eur=round(pos_eur * (risk_pct / 100.0), 2),
        expected_net_edge_pct=round(net_edge_pct, 2),
        stay_out_reasons=stay_out,
        bull_trigger=f"Herstel boven €{entry:.6f} met richting target €{target_px:.6f}",
        bear_trigger=f"Doorbraak onder stop €{stop_px:.6f} (invalidering < €{invalidation_px:.6f})",
        psychology_checklist=checklist,
    )


# ============================================================================
# 5. FASE 3 — VALIDATIEPOORT, STRESS-TEST & MISTAKE REVIEW
# ============================================================================

def evaluate_strategy_gate(
    train_return_pct: float,
    oos_return_pct: float,
    max_drawdown_pct: float,
    trade_count: int,
    friction_roundtrip_pct: float = DEFAULT_FRICTION_ROUNDTRIP_PCT,
    min_trades: int = 20,
    min_oos_pct: float = 0.0,
    max_dd_pct: float = 12.0,
) -> Dict[str, Any]:
    """
    Validatiepoort (/backtest-plan):
    Controleert aantal trades, frictie-gecorrigeerd OOS-rendement en maximale drawdown.
    """
    net_oos_pct = float(oos_return_pct) - (float(friction_roundtrip_pct) * 0.25)
    reasons: List[str] = []
    if int(trade_count) < int(min_trades):
        reasons.append(f"te_weinig_trades_{trade_count}_lt_{min_trades}")
    if net_oos_pct < float(min_oos_pct):
        reasons.append(f"oos_netto_{net_oos_pct:.2f}%_lt_{min_oos_pct:.2f}%")
    if abs(float(max_drawdown_pct)) > float(max_dd_pct):
        reasons.append(f"drawdown_{abs(float(max_drawdown_pct)):.2f}%_gt_{max_dd_pct:.2f}%")

    return {
        "passed": len(reasons) == 0,
        "train_return_pct": round(float(train_return_pct), 3),
        "oos_return_pct": round(float(oos_return_pct), 3),
        "net_oos_after_friction_adj_pct": round(net_oos_pct, 3),
        "max_drawdown_pct": round(abs(float(max_drawdown_pct)), 3),
        "trade_count": int(trade_count),
        "reasons": reasons,
    }


def run_stress_test(
    portfolio_eur: float,
    positions: Sequence[Dict[str, Any]],
    shock_pcts: Sequence[float] = (-5.0, -10.0, -20.0),
) -> List[Dict[str, Any]]:
    """
    /stress-test & /portfolio-review:
    Simuleert schokscenario's op open posities en totale portefeuillewaarde.
    Elke positie mag {"market": ..., "value_eur": ..., "beta": ...} bevatten.
    """
    port = max(0.0, float(portfolio_eur))
    results: List[Dict[str, Any]] = []
    for shock in shock_pcts:
        s_pct = float(shock)
        est_loss_eur = 0.0
        for pos in positions:
            val = max(0.0, float(pos.get("value_eur") or 0.0))
            beta = max(0.1, min(3.0, float(pos.get("beta") or 1.0)))
            pos_shock = (s_pct / 100.0) * beta
            est_loss_eur += val * pos_shock
        stressed_port = max(0.0, port + est_loss_eur)
        results.append({
            "shock_pct": s_pct,
            "estimated_pnl_eur": round(est_loss_eur, 2),
            "stressed_portfolio_eur": round(stressed_port, 2),
        })
    return results


def generate_mistake_review(
    closed_trades: Sequence[Dict[str, Any]],
    worst_coins: Optional[Sequence[Tuple[str, float]]] = None,
) -> List[Dict[str, str]]:
    """
    /mistake-review:
    Detecteert herhaalde foutpatronen uit gesloten trades en koppelt precies één fix.
    """
    fixes: List[Dict[str, str]] = []
    stops = [t for t in closed_trades if (t.get("reason") or "").lower() == "stop"]
    stop_losses = [t for t in stops if float(t.get("pnl_eur") or 0.0) < 0]
    if len(stop_losses) >= 5 and len(stops) > 0:
        win_rate_stops = sum(1 for t in stops if float(t.get("pnl_eur") or 0.0) > 0) / len(stops)
        if win_rate_stops < 0.15:
            fixes.append({
                "patroon": f"Harde stops slaan vrijwel zonder winst af ({len(stop_losses)} verlies-stops)",
                "enige_fix": "Verhoog ATR-stop mult in range/mean-reversion naar >=1.90 en eis wick-bevestiging",
            })

    manuals = [t for t in closed_trades if (t.get("regime") or "").upper() == "MANUAL"]
    manual_pnl = sum(float(t.get("pnl_eur") or 0.0) for t in manuals)
    if len(manuals) >= 3 and manual_pnl < -1.0:
        fixes.append({
            "patroon": f"MANUAL-trades leveren netto verlies op ({len(manuals)} trades, EUR {manual_pnl:.2f})",
            "enige_fix": "Pas verplichte /psychology-check en positielimiet toe vóór handmatige orders",
        })

    if worst_coins:
        bad_list = [f"{m} ({pnl:+.2f})" for m, pnl in worst_coins if float(pnl) <= -0.35]
        if bad_list:
            fixes.append({
                "patroon": f"Herhaalde verliesmunten: {', '.join(bad_list)}",
                "enige_fix": "Activeer uitsluitlijst / 240m cooldown na >=2 verlies-exits",
            })

    if not fixes:
        fixes.append({
            "patroon": "Geen dominant nieuw verliespatroon gedetecteerd",
            "enige_fix": "Houd frictie-gecorrigeerde OOS-poort en positiegrootte constant",
        })
    return fixes


if __name__ == "__main__":
    sample_closes = [100.0, 99.4, 98.8, 98.1, 97.5, 96.8, 96.2, 95.5, 94.9, 94.2,
                     93.8, 93.3, 92.9, 92.5, 92.1, 91.7, 91.4, 91.2, 91.5, 91.9]
    suite = QuantStrategySuite(friction_roundtrip_pct=0.60)
    print("Mean Reversion:", suite.eval_02_mean_reversion(sample_closes, rsi_v=29.0))
    plan = build_trading_plan(
        market="SAGA-EUR",
        regime="BOLLINGER_DIP",
        strategy="02_MEAN_REVERSION",
        entry_price=91.9,
        atr_val=1.4,
        atr_stop_mult=1.55,
        cash_eur=78.62,
        z_score=compute_zscore(sample_closes),
        fng_score=19,
        recent_trades=[{"market": "SOLV-EUR", "pnl_eur": -0.68, "reason": "stop"}],
    )
    print("TradingPlan:", plan.to_dict())
