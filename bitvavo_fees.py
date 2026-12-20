"""Bitvavo Fee, Slippage & Trading-Rules Engine (v4.0 — 07 May 2026).

Single source of truth voor:
- Categorie A: alle crypto EUR-markten (maker 0.15% / taker 0.25% @ €0+)
- Categorie B: alle crypto USDC-markten (maker 0.05% / taker 0.05% @ €0+)
- Categorie C: stablecoin-paren (USDC-EUR, EUROP-EUR, EURCV-EUR, USDCV-EUR, EURC-USDC)
- Categorie D: EURC-EUR (maker 0.00% / taker 0.01%)
- Margin leenkosten: 0.0023% / uur + 2.0% liquidatiekosten
- Post-Only, Order Minimums & Reference Price / Spread Protection checks
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

OrderRole = Literal["maker", "taker"]
Category = Literal["A", "B", "C", "D"]

# (min_30d_volume_eur, maker_pct, taker_pct) — aflopend gesorteerd op volume
TIER_A_EUR: List[Tuple[float, float, float]] = [
    (100_000_000.0, 0.00, 0.02),
    (25_000_000.0, 0.00, 0.04),
    (10_000_000.0, 0.00, 0.08),
    (5_000_000.0, 0.01, 0.10),
    (2_500_000.0, 0.03, 0.12),
    (1_000_000.0, 0.05, 0.14),
    (500_000.0, 0.08, 0.16),
    (250_000.0, 0.09, 0.18),
    (100_000.0, 0.10, 0.20),
    (0.0, 0.15, 0.25),
]

TIER_B_USDC: List[Tuple[float, float, float]] = [
    (100_000_000.0, 0.00, 0.01),
    (25_000_000.0, 0.00, 0.02),
    (10_000_000.0, 0.00, 0.05),
    (5_000_000.0, 0.04, 0.05),
    (2_500_000.0, 0.04, 0.05),
    (1_000_000.0, 0.05, 0.05),
    (500_000.0, 0.05, 0.05),
    (250_000.0, 0.05, 0.05),
    (100_000.0, 0.05, 0.05),
    (0.0, 0.05, 0.05),
]

TIER_C_STABLE: List[Tuple[float, float, float]] = [
    (10_000_000.0, 0.00, 0.01),
    (5_000_000.0, 0.00, 0.01),
    (2_500_000.0, 0.00, 0.01),
    (1_000_000.0, 0.01, 0.01),
    (500_000.0, 0.02, 0.02),
    (250_000.0, 0.04, 0.04),
    (100_000.0, 0.06, 0.06),
    (0.0, 0.10, 0.10),
]

TIER_D_EURC_EUR: List[Tuple[float, float, float]] = [
    (0.0, 0.00, 0.01),
]

CATEGORY_C_PAIRS = {"USDC-EUR", "EUROP-EUR", "EURCV-EUR", "USDCV-EUR", "EURC-USDC"}
CATEGORY_D_PAIRS = {"EURC-EUR"}

MARGIN_HOURLY_BORROW_PCT: float = 0.0023
MARGIN_LIQUIDATION_FEE_PCT: float = 2.00


@dataclass(frozen=True)
class FeeBreakdown:
    market: str
    category: Category
    volume_30d_eur: float
    entry_role: OrderRole
    exit_role: OrderRole
    entry_fee_pct: float
    exit_fee_pct: float
    spread_slippage_pct: float
    margin_borrow_pct: float
    total_roundtrip_pct: float
    counts_toward_30d_volume: bool

    @property
    def maker_advantage_pct(self) -> float:
        """Hoeveel je bespaart door entry+exit als maker vs taker te doen."""
        if self.category == "A":
            m, t = lookup_fee_rates("A", self.volume_30d_eur)
            return round((t - m) * 2.0, 4)
        if self.category == "B":
            m, t = lookup_fee_rates("B", self.volume_30d_eur)
            return round((t - m) * 2.0, 4)
        if self.category == "C":
            m, t = lookup_fee_rates("C", self.volume_30d_eur)
            return round((t - m) * 2.0, 4)
        return 0.01


def classify_market(market: str) -> Category:
    m = (market or "").strip().upper().replace("/", "-")
    if m in CATEGORY_D_PAIRS:
        return "D"
    if m in CATEGORY_C_PAIRS:
        return "C"
    if m.endswith("-USDC"):
        return "B"
    return "A"


def counts_toward_volume_tier(market: str) -> bool:
    """Stablecoin-paren tellen volgens Bitvavo NIET mee voor de 30d-volumekorting."""
    return classify_market(market) in ("A", "B")


def lookup_fee_rates(category: Category, volume_30d_eur: float = 0.0) -> Tuple[float, float]:
    vol = max(0.0, float(volume_30d_eur or 0.0))
    table = (
        TIER_D_EURC_EUR if category == "D"
        else TIER_C_STABLE if category == "C"
        else TIER_B_USDC if category == "B"
        else TIER_A_EUR
    )
    for threshold, maker_pct, taker_pct in table:
        if vol >= threshold:
            return maker_pct, taker_pct
    return table[-1][1], table[-1][2]


def compute_roundtrip_friction(
    market: str,
    volume_30d_eur: float = 0.0,
    entry_role: OrderRole = "taker",
    exit_role: OrderRole = "taker",
    est_spread_slippage_pct: float = 0.10,
    is_margin: bool = False,
    expected_hold_hours: float = 0.0,
) -> FeeBreakdown:
    """Bereken de exacte roundtrip-frictie in procenten volgens Bitvavo's fee-structuur."""
    m = (market or "").strip().upper().replace("/", "-")
    cat = classify_market(m)
    maker_pct, taker_pct = lookup_fee_rates(cat, volume_30d_eur)
    entry_fee = maker_pct if entry_role == "maker" else taker_pct
    exit_fee = maker_pct if exit_role == "maker" else taker_pct
    borrow_pct = (
        max(0.0, float(expected_hold_hours)) * MARGIN_HOURLY_BORROW_PCT
        if is_margin else 0.0
    )
    slip = max(0.0, float(est_spread_slippage_pct or 0.0))
    total = entry_fee + exit_fee + slip + borrow_pct
    return FeeBreakdown(
        market=m,
        category=cat,
        volume_30d_eur=round(max(0.0, float(volume_30d_eur or 0.0)), 2),
        entry_role=entry_role,
        exit_role=exit_role,
        entry_fee_pct=round(entry_fee, 4),
        exit_fee_pct=round(exit_fee, 4),
        spread_slippage_pct=round(slip, 4),
        margin_borrow_pct=round(borrow_pct, 4),
        total_roundtrip_pct=round(total, 4),
        counts_toward_30d_volume=counts_toward_volume_tier(m),
    )


def build_post_only_order_params(
    market: str,
    side: Literal["buy", "sell"],
    amount: float,
    best_bid: float,
    best_ask: float,
    tick_size: Optional[float] = None,
    improve_ticks: int = 1,
) -> Dict[str, object]:
    """Bouw een Bitvavo CLOB Post-Only limitorder zodat je maker-fee (0.15%) pakt i.p.v. taker (0.25%)."""
    bid, ask = float(best_bid), float(best_ask)
    if bid <= 0.0 or ask <= 0.0 or ask < bid:
        raise ValueError("Ongeldig orderboek (bid/ask)")
    tick = float(tick_size) if (tick_size and tick_size > 0) else max(bid * 0.0001, 1e-8)
    spread = ask - bid

    if side == "buy":
        price = bid + (tick * improve_ticks) if spread > tick * (improve_ticks + 1) else bid
        price = min(price, ask - tick)
    else:
        price = ask - (tick * improve_ticks) if spread > tick * (improve_ticks + 1) else ask
        price = max(price, bid + tick)

    return {
        "market": market.upper().strip(),
        "side": side,
        "orderType": "limit",
        "amount": str(amount),
        "price": f"{price:.8f}".rstrip("0").rstrip("."),
        "postOnly": True,
        "timeInForce": "GTC",
        "selfTradePrevention": "decrementAndCancel",
    }


def check_bitvavo_order_guard(
    market: str,
    notional_eur: float,
    bid: float,
    ask: float,
    min_order_eur: float = 5.0,
    max_spread_pct: float = 0.80,
    is_margin: bool = False,
) -> Tuple[bool, str]:
    """Controleer Bitvavo Market Protections en eigen kosten-/risicoregels."""
    if notional_eur < min_order_eur:
        return False, f"Orderwaarde €{notional_eur:.2f} onder minimum €{min_order_eur:.2f}"
    if bid <= 0.0 or ask <= 0.0 or ask < bid:
        return False, "Ongeldig orderboek (bid/ask)"
    mid = (bid + ask) / 2.0
    spread_pct = ((ask - bid) / mid) * 100.0
    if spread_pct > max_spread_pct:
        return False, f"Spread {spread_pct:.2f}% > max {max_spread_pct:.2f}% (risico op slechte fill)"
    if is_margin:
        return False, "Margin geblokkeerd door RiskGuard (0.0023%/u leenkosten + 2% liquidatiekosten)"
    return True, f"ok (spread {spread_pct:.2f}%)"
