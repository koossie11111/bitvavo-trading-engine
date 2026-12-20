"""Execution bridge tussen TradingEngine en FridayDesk (cash-sync & idempotente evaluatie)."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def sync_engine_cash_eur(engine: Any, live_eur: Optional[float] = None) -> float:
    """Synchroniseert `engine.cash_eur` met de engine/DB (en optioneel live Bitvavo EUR)."""
    db_cash = 0.0
    if hasattr(engine, "cash") and callable(engine.cash):
        db_cash = _safe_float(engine.cash(), 0.0)
    elif hasattr(engine, "start_capital"):
        db_cash = _safe_float(engine.start_capital, 0.0)

    synced = db_cash
    if getattr(engine, "mode", "paper") == "live" and live_eur is not None:
        ex_eur = _safe_float(live_eur, -1.0)
        if ex_eur >= 0.0:
            synced = ex_eur

    setattr(engine, "cash_eur", round(synced, 4))
    return synced


def evaluate_execution(
    engine: Any,
    desk: Any,
    market: str,
    side: str = "buy",
    regime: str = "SCAN_KOOP",
    rationale: str = "",
    notional_eur: Optional[float] = None,
    sent: Optional[Dict[str, Any]] = None,
    live_eur: Optional[float] = None,
    proposal_cooldown_sec: float = 300.0,
) -> Dict[str, Any]:
    """Evalueert cash, RiskGuard en idempotente routing naar FridayDesk.

    Returns dict met:
      - action: "direct_open" | "queued_proposal" | "vetoed" | "duplicate" | "skip"
      - cash_eur: float
      - verdict: dict | None
      - proposal: dict | None
    """
    market_u = str(market).upper().strip()
    side_l = str(side).lower().strip()
    cash_eur = sync_engine_cash_eur(engine, live_eur=live_eur)

    min_order = _safe_float(getattr(engine, "min_order", 6.0), 6.0)
    if side_l == "buy" and cash_eur < min_order:
        return {
            "action": "skip",
            "reason": f"insufficient_cash ({cash_eur:.2f} < {min_order:.2f})",
            "cash_eur": cash_eur,
            "verdict": None,
            "proposal": None,
        }

    # Optionele korte cooldown-cache op de engine om spam bij snelle ticks te voorkomen
    cache = getattr(engine, "_bridge_proposal_ts", None)
    if not isinstance(cache, dict):
        cache = {}
        setattr(engine, "_bridge_proposal_ts", cache)

    key = f"{market_u}:{side_l}"
    now = time.time()
    last_ts = _safe_float(cache.get(key), 0.0)
    if proposal_cooldown_sec > 0 and (now - last_ts) < proposal_cooldown_sec:
        return {
            "action": "duplicate",
            "reason": "bridge_cooldown",
            "cash_eur": cash_eur,
            "verdict": None,
            "proposal": None,
        }

    risk_guard = getattr(desk, "risk_guard", None) if desk is not None else None
    verdict = None
    if risk_guard is not None and hasattr(risk_guard, "evaluate_setup"):
        verdict = risk_guard.evaluate_setup(
            market=market_u,
            side=side_l,
            notional_eur=notional_eur,
            regime=regime,
        )
        if verdict.get("veto"):
            return {
                "action": "vetoed",
                "reason": "; ".join(verdict.get("reasons") or []),
                "cash_eur": cash_eur,
                "verdict": verdict,
                "proposal": None,
            }

    # Bepaal of we direct mogen openen of via FridayDesk wachtrij routeren
    mode = str(getattr(engine, "mode", "paper")).lower()
    open_trades = engine.open_trades() if hasattr(engine, "open_trades") else []
    max_pos = int(getattr(engine, "max_positions", 15))
    sent_ctx = sent or (engine.get_sentiment_context() if hasattr(engine, "get_sentiment_context") else {})
    fng = int(_safe_float(sent_ctx.get("fng_score"), 50))
    breadth = _safe_float(sent_ctx.get("breadth_pct"), 50.0)

    route_to_desk = False
    if mode == "live":
        route_to_desk = True
    elif bool((verdict or {}).get("requires_approval")):
        route_to_desk = True
    elif (fng <= 20) or (breadth < 25.0) or (len(open_trades) >= max(1, max_pos - 1)):
        route_to_desk = True

    if route_to_desk and desk is not None and hasattr(desk, "queue_trade_proposal"):
        prop = desk.queue_trade_proposal(
            market=market_u,
            side=side_l,
            notional_eur=notional_eur,
            regime=regime,
            rationale=rationale,
            skip_if_exists=True,
        )
        status = prop.get("status")
        if status in ("pending", "duplicate"):
            cache[key] = now
            return {
                "action": "queued_proposal" if status == "pending" else "duplicate",
                "reason": status,
                "cash_eur": cash_eur,
                "verdict": verdict,
                "proposal": prop,
            }
        if status == "vetoed":
            return {
                "action": "vetoed",
                "reason": "; ".join((prop.get("risk") or {}).get("reasons") or []),
                "cash_eur": cash_eur,
                "verdict": verdict,
                "proposal": prop,
            }

    return {
        "action": "direct_open",
        "reason": "approved_direct",
        "cash_eur": cash_eur,
        "verdict": verdict,
        "proposal": None,
    }
