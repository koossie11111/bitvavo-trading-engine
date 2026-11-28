import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# =============================================================================
# CONFIGURATIE — MAX 15 OPEN TRADES & BREDE SIGNALEN
# =============================================================================
MAX_OPEN_TRADES = 15
ROUND_TRIP_FEE_PCT = 0.60       # Conservatieve kosten + slippage buffer (%)
MIN_NET_TARGET_PCT = 0.85      # Minimale verwachte koersruimte na kosten (%)
MAX_NEWS_AGE_SEC = 3600        # Nieuws ouder dan 60 min telt niet meer als verse katalysator

ROLE_CAPS = {
    "NEWS_SCOUT": 6,
    "RS_TREND": 6,
    "BOLLINGER_DIP": 5,
}

EXTRA_FEED_URLS = [
    # Voeg hier eventueel eigen RSS / JSON-feeds (bijv. Google News RSS of eigen proxy) aan toe
    "https://cointelegraph.com/rss",
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://decrypt.co/feed",
    "https://cryptoslate.com/feed/",
]

HIGH_IMPACT_KEYWORDS = {
    "listing": 28, "listed": 25, "binance": 22, "coinbase": 22, "bitvavo": 25,
    "mainnet": 22, "upgrade": 18, "partnership": 16, "etf": 20, "burn": 18,
    "launch": 16, "integration": 14, "approval": 20, "staking": 12,
}

NEGATIVE_KEYWORDS = {
    "hack": -45, "exploit": -45, "drained": -45, "delist": -40, "delisting": -40,
    "lawsuit": -30, "sec": -20, "scam": -45, "rug": -45, "halt": -35,
    "outage": -25, "breach": -40, " insolvency": -50, "insolvency": -50,
}

COIN_ALIASES = {
    "BTC": ["bitcoin", "btc"],
    "ETH": ["ethereum", "eth"],
    "SOL": ["solana", "sol"],
    "XRP": ["xrp", "ripple"],
    "ADA": ["cardano", "ada"],
    "LINK": ["chainlink", "link"],
    "AVAX": ["avalanche", "avax"],
    "DOT": ["polkadot", "dot"],
    "SUI": ["sui"],
    "RENDER": ["render", "rndr"],
    "FET": ["fetch.ai", "fet", "asi"],
    "AAVE": ["aave"],
    "UNI": ["uniswap", "uni"],
}


@dataclass
class NewsSignal:
    symbol: str
    score: float
    age_sec: float
    title: str
    source: str
    risk_flag: bool = False


@dataclass
class FunnelTracker:
    drops: Dict[str, int] = field(default_factory=dict)
    role_pnl: Dict[str, float] = field(default_factory=lambda: {
        "NEWS_SCOUT": 0.0,
        "RS_TREND": 0.0,
        "BOLLINGER_DIP": 0.0,
    })
    role_trades: Dict[str, int] = field(default_factory=lambda: {
        "NEWS_SCOUT": 0,
        "RS_TREND": 0,
        "BOLLINGER_DIP": 0,
    })

    def drop(self, reason: str) -> None:
        self.drops[reason] = self.drops.get(reason, 0) + 1

    def record_close(self, role: str, pnl_eur: float) -> None:
        r = role if role in self.role_pnl else "BOLLINGER_DIP"
        self.role_pnl[r] = round(self.role_pnl[r] + float(pnl_eur), 4)
        self.role_trades[r] = self.role_trades.get(r, 0) + 1


# =============================================================================
# NIEUWS- & KATALYSATOR-SCANNER
# =============================================================================
class CatalystScanner:
    def __init__(self, feeds: Optional[List[str]] = None, cache_ttl_sec: int = 120):
        self.feeds = feeds or list(EXTRA_FEED_URLS)
        self.cache_ttl_sec = cache_ttl_sec
        self._last_fetch = 0.0
        self._cached_items: List[dict] = []

    def _fetch_rss(self, url: str) -> List[dict]:
        items = []
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            raw = resp.read()
        root = ET.fromstring(raw)
        now = time.time()
        for item in root.findall(".//item")[:25]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if not title:
                continue
            items.append({
                "title": title,
                "link": link,
                "source": url.split("/")[2],
                "ts": now,
            })
        return items

    def refresh(self, force: bool = False) -> List[dict]:
        now = time.time()
        if not force and (now - self._last_fetch) < self.cache_ttl_sec and self._cached_items:
            return self._cached_items
        collected = []
        for url in self.feeds:
            try:
                collected.extend(self._fetch_rss(url))
            except Exception:
                continue
        self._cached_items = collected
        self._last_fetch = now
        return self._cached_items

    def score_coin(self, market: str) -> Optional[NewsSignal]:
        base = market.split("-")[0].upper()
        aliases = COIN_ALIASES.get(base, [base.lower()])
        items = self.refresh()
        now = time.time()
        best: Optional[NewsSignal] = None

        for it in items:
            txt = f"{it.get('title', '')} {it.get('link', '')}".lower()
            if not any(a.lower() in txt for a in aliases):
                continue
            age = max(0.0, now - float(it.get("ts", now)))
            if age > MAX_NEWS_AGE_SEC:
                continue

            score = 10.0
            risk = False
            for kw, pts in HIGH_IMPACT_KEYWORDS.items():
                if kw in txt:
                    score += pts
            for kw, pts in NEGATIVE_KEYWORDS.items():
                if kw in txt:
                    score += pts
                    risk = True

            # Versheidsbonus: < 15 min krijgt 1.3x, < 30 min 1.15x
            if age <= 900:
                score *= 1.30
            elif age <= 1800:
                score *= 1.15

            cand = NewsSignal(
                symbol=base,
                score=round(score, 2),
                age_sec=round(age, 1),
                title=it.get("title", ""),
                source=it.get("source", "rss"),
                risk_flag=risk,
            )
            if best is None or cand.score > best.score:
                best = cand

        return best


# =============================================================================
# BOT-ROL SELECTIE & POORTWACHTER (VOOR MAX 15 OPEN TRADES)
# =============================================================================
def can_open_trade(
    open_positions: List[dict],
    role: str,
    max_total: int = MAX_OPEN_TRADES,
) -> Tuple[bool, str]:
    if len(open_positions) >= max_total:
        return False, f"max_open_trades ({max_total})"
    role_count = sum(1 for p in open_positions if p.get("role") == role)
    cap = ROLE_CAPS.get(role, max_total)
    if role_count >= cap:
        return False, f"role_cap_{role} ({cap})"
    return True, "ok"


def classify_opportunity(
    market: str,
    price_change_1h_pct: float,
    btc_change_1h_pct: float,
    vol_ratio: float,
    rsi: float,
    bb_pos_pct: float,          # 0.0 = onderband, 0.5 = middenband, 1.0 = bovenband
    fng_score: int,
    expected_upside_pct: float,
    news_sig: Optional[NewsSignal],
    tracker: FunnelTracker,
) -> Optional[dict]:
    # 1. Negatief nieuws blokkeert direct instappen
    if news_sig and news_sig.risk_flag:
        tracker.drop("negative_news")
        return None

    # 2. Netto edge na Bitvavo-kosten + slippage
    net_upside_pct = expected_upside_pct - ROUND_TRIP_FEE_PCT
    if net_upside_pct < MIN_NET_TARGET_PCT:
        tracker.drop("net_edge_too_low")
        return None

    rel_strength_1h = price_change_1h_pct - btc_change_1h_pct

    # Rol A: Nieuws + vers volume-momentum
    if news_sig and news_sig.score >= 25.0 and vol_ratio >= 1.8 and price_change_1h_pct >= 1.2:
        return {
            "role": "NEWS_SCOUT",
            "net_upside_pct": round(net_upside_pct, 2),
            "rel_strength_1h": round(rel_strength_1h, 2),
            "news_score": news_sig.score,
            "reason": f"Nieuws ({news_sig.score:.0f}pt) + vol {vol_ratio:.1f}x + RS {rel_strength_1h:+.1f}%",
        }

    # Rol B: Relatieve kracht t.o.v. BTC in gezonde/herstellende fase
    if fng_score >= 15 and rel_strength_1h >= 1.8 and vol_ratio >= 1.35 and 48 <= rsi <= 72:
        return {
            "role": "RS_TREND",
            "net_upside_pct": round(net_upside_pct, 2),
            "rel_strength_1h": round(rel_strength_1h, 2),
            "news_score": news_sig.score if news_sig else 0.0,
            "reason": f"RS vs BTC {rel_strength_1h:+.1f}% + vol {vol_ratio:.1f}x + RSI {rsi:.0f}",
        }

    # Rol C: Bollinger-dip (sterk in Extreme Fear / zijwaarts herstel richting middenband)
    if bb_pos_pct <= 0.18 and rsi <= 38 and vol_ratio >= 0.9:
        return {
            "role": "BOLLINGER_DIP",
            "net_upside_pct": round(net_upside_pct, 2),
            "rel_strength_1h": round(rel_strength_1h, 2),
            "news_score": news_sig.score if news_sig else 0.0,
            "reason": f"Bollinger-dip (pos {bb_pos_pct:.2f}, RSI {rsi:.0f}, F&G {fng_score})",
        }

    if rel_strength_1h < 1.8:
        tracker.drop("weak_rs_btc")
    elif vol_ratio < 1.2:
        tracker.drop("low_volume")
    else:
        tracker.drop("no_role_match")
    return None
