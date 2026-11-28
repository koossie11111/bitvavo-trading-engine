"""Catalyst & Multi-Role Opportunity Layer for Bitvavo Trading Engine v3.

Tuned for Extreme Fear / low-breadth regimes:
- Prioritizes BOLLINGER_DIP setups with verified net upside above round-trip fees (10/10 win track record).
- Tightens REBOUND and RS_TREND filters during weak market breadth (<35%) and Extreme Fear (F&G <= 25).
- Enforces per-role position caps up to MAX_OPEN_TRADES (15).
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
import hashlib
import os
import re
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET

MAX_OPEN_TRADES = max(1, int(os.getenv("MAX_OPEN_TRADES", os.getenv("MAX_OPEN_POSITIONS", "15"))))
ROUND_TRIP_COST_PCT = float(os.getenv("ROUND_TRIP_COST_PCT", "0.60"))

ROLE_CAPS = {
    "BOLLINGER_DIP": 8,
    "NEWS_SCOUT": 4,
    "RS_TREND": 3,
}

FEEDS = [
    {"source": "CoinDesk", "url": "https://www.coindesk.com/arc/outboundfeeds/rss/"},
    {"source": "Cointelegraph", "url": "https://cointelegraph.com/rss"},
    {"source": "Decrypt", "url": "https://decrypt.co/feed"},
    {"source": "CryptoSlate", "url": "https://cryptoslate.com/feed/"},
]

CATALYST_POS = {
    "approve", "approved", "approval", "etf", "listing", "listed", "partnership",
    "mainnet", "upgrade", "launch", "institutional", "inflow", "inflows", "breakout",
    "surge", "adoption", "greenlight", "integration", "staking", "buyback", "burn",
}

CATALYST_NEG = {
    "hack", "hacked", "exploit", "drained", "ban", "banned", "lawsuit", "sue", "sued",
    "delist", "delisting", "halt", "outage", "breach", "fraud", "insolvency", "bankrupt",
    "sec", "subpoena", "liquidation", "crash", "plunge",
}

ALIASES = {
    "BITCOIN": "BTC", "ETHEREUM": "ETH", "SOLANA": "SOL", "RIPPLE": "XRP",
    "CARDANO": "ADA", "CHAINLINK": "LINK", "AVALANCHE": "AVAX", "POLKADOT": "DOT",
    "DOGECOIN": "DOGE", "LITECOIN": "LTC", "UNISWAP": "UNI", "ARBITRUM": "ARB",
    "OPTIMISM": "OP", "APTOS": "APT", "COSMOS": "ATOM", "TONCOIN": "TON",
}


class FunnelTracker:
    """Tracks candidate funnel drops and realized PnL per opportunity role."""

    def __init__(self):
        self._lock = threading.Lock()
        self.drops = {}
        self.role_pnl = {"BOLLINGER_DIP": 0.0, "NEWS_SCOUT": 0.0, "RS_TREND": 0.0}
        self.role_trades = {"BOLLINGER_DIP": 0, "NEWS_SCOUT": 0, "RS_TREND": 0}

    def drop(self, reason):
        if not reason:
            return
        with self._lock:
            self.drops[reason] = self.drops.get(reason, 0) + 1

    def record_close(self, role, pnl_eur):
        with self._lock:
            self.role_pnl[role] = round(self.role_pnl.get(role, 0.0) + float(pnl_eur or 0.0), 4)
            self.role_trades[role] = self.role_trades.get(role, 0) + 1


class CatalystScanner:
    """Concurrent RSS news catalyst scorer per coin symbol."""

    def __init__(self, ttl_sec=300):
        self.ttl_sec = ttl_sec
        self._lock = threading.Lock()
        self._last_fetch = 0.0
        self._events = []

    def _fetch_feed(self, feed):
        req = urllib.request.Request(feed["url"], headers={"User-Agent": "BitvavoCatalyst/2.0"})
        with urllib.request.urlopen(req, timeout=6) as r:
            xml_bytes = r.read()
        root = ET.fromstring(xml_bytes)
        items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
        out = []
        now = time.time()
        for item in items[:12]:
            t_el = item.find("title")
            if t_el is None:
                t_el = item.find("{http://www.w3.org/2005/Atom}title")
            title = (t_el.text or "").strip() if t_el is not None else ""
            if not title:
                continue
            p_el = item.find("pubDate")
            if p_el is None:
                p_el = item.find("{http://www.w3.org/2005/Atom}updated")
            pub_raw = (p_el.text or "").strip() if p_el is not None else ""
            try:
                pub_ts = parsedate_to_datetime(pub_raw).timestamp() if pub_raw else now
            except Exception:
                pub_ts = now
            age_h = max(0.0, (now - pub_ts) / 3600.0)
            if age_h > 8.0:
                continue
            low = title.lower()
            words = set(re.findall(r"[a-z0-9]+", low))
            pos = len(words & CATALYST_POS)
            neg = len(words & CATALYST_NEG)
            score = pos - (neg * 1.5)
            if score == 0:
                continue
            syms = set()
            for alias, sym in ALIASES.items():
                if alias.lower() in words:
                    syms.add(sym)
            for tok in re.findall(r"\b[A-Z]{2,6}\b", title):
                if tok not in {"THE", "AND", "FOR", "WITH", "FROM", "ETF", "SEC", "USD", "EUR", "CEO", "NEW"}:
                    syms.add(tok)
            decay = 1.0 if age_h <= 2.0 else (0.65 if age_h <= 4.0 else 0.35)
            out.append({
                "uid": hashlib.sha1(title.encode("utf-8")).hexdigest()[:16],
                "source": feed["source"],
                "title": title,
                "score": round(score * decay, 2),
                "syms": syms,
            })
        return out

    def refresh(self, force=False):
        now = time.time()
        with self._lock:
            if not force and (now - self._last_fetch) < self.ttl_sec:
                return
            self._last_fetch = now
        collected = []
        with ThreadPoolExecutor(max_workers=len(FEEDS)) as pool:
            futs = [pool.submit(self._fetch_feed, f) for f in FEEDS]
            for fut in as_completed(futs, timeout=10):
                try:
                    collected.extend(fut.result())
                except Exception:
                    continue
        with self._lock:
            self._events = collected

    def score_coin(self, market):
        sym = str(market).upper().split("-")[0]
        with self._lock:
            events = list(self._events)
        net = 0.0
        headlines = []
        for ev in events:
            if sym in ev["syms"]:
                net += ev["score"]
                headlines.append(f"[{ev['source']}] {ev['title']}")
        return {"score": round(net, 2), "headlines": headlines[:3]}


def can_open_trade(open_positions, role, max_total=MAX_OPEN_TRADES):
    if len(open_positions) >= int(max_total):
        return False, f"max_total_{max_total}"
    cap = ROLE_CAPS.get(role, 4)
    in_role = sum(1 for p in open_positions if (p.get("role") or "RS_TREND") == role)
    if in_role >= cap:
        return False, f"role_cap_{role}_{cap}"
    return True, "ok"


def classify_opportunity(
    market,
    price_change_1h_pct,
    btc_change_1h_pct,
    vol_ratio,
    rsi,
    bb_pos_pct,
    fng_score,
    expected_upside_pct,
    news_sig=None,
    tracker=None,
    breadth_pct=None,
    mid_upside_pct=None,
):
    """Classifies a market into BOLLINGER_DIP, NEWS_SCOUT, or RS_TREND with net-of-fee filtering."""
    news_sig = news_sig or {"score": 0.0, "headlines": []}
    news_score = float(news_sig.get("score") or 0.0)
    net_upside = float(expected_upside_pct or 0.0) - ROUND_TRIP_COST_PCT
    net_mid_upside = (float(mid_upside_pct) - ROUND_TRIP_COST_PCT) if mid_upside_pct is not None else net_upside

    if news_score <= -1.2:
        if tracker:
            tracker.drop("neg_news_catalyst")
        return None

    fear_or_weak = int(fng_score or 50) <= 25 or (breadth_pct is not None and float(breadth_pct) < 35.0)

    # 1. NEWS_SCOUT: strong positive catalyst + active volume confirmation
    if news_score >= 1.5 and float(vol_ratio or 0.0) >= 1.25 and 35.0 <= float(rsi or 50.0) <= 74.0 and net_upside >= 0.55:
        return {
            "market": market,
            "role": "NEWS_SCOUT",
            "net_upside_pct": round(net_upside, 2),
            "news_score": news_score,
            "reason": f"Nieuws-katalysator (+{news_score:.1f}, vol {vol_ratio:.1f}x, netto +{net_upside:.2f}%)",
        }

    # 2. BOLLINGER_DIP: proven mean-reversion setup (10/10 wins on bollinger_middle)
    # Require clear room to Bollinger middle (>0.45% net after 0.60% round-trip cost) so dips pay off
    bb_cap = 0.16 if fear_or_weak else 0.12
    rsi_cap = 37.0 if int(fng_score or 50) <= 20 else 34.0
    if (
        float(bb_pos_pct or 0.5) <= bb_cap
        and float(rsi or 50.0) <= rsi_cap
        and float(vol_ratio or 0.0) >= 0.90
        and net_mid_upside >= 0.45
    ):
        return {
            "market": market,
            "role": "BOLLINGER_DIP",
            "net_upside_pct": round(net_mid_upside, 2),
            "news_score": news_score,
            "reason": f"Bollinger-dip (pos {bb_pos_pct:.2f}, RSI {rsi:.0f}, F&G {fng_score}, netto +{net_mid_upside:.2f}%)",
        }

    # 3. RS_TREND: relative strength vs BTC — blocked in Extreme Fear / weak breadth unless exceptional strength
    rel_strength = float(price_change_1h_pct or 0.0) - float(btc_change_1h_pct or 0.0)
    min_rs = 3.2 if fear_or_weak else 1.8
    min_vol = 1.65 if fear_or_weak else 1.25
    if (
        rel_strength >= min_rs
        and float(price_change_1h_pct or 0.0) >= (1.5 if fear_or_weak else 0.6)
        and float(vol_ratio or 0.0) >= min_vol
        and 44.0 <= float(rsi or 50.0) <= 71.0
        and net_upside >= 0.65
    ):
        return {
            "market": market,
            "role": "RS_TREND",
            "net_upside_pct": round(net_upside, 2),
            "news_score": news_score,
            "reason": f"Relatieve kracht ({rel_strength:+.1f}% vs BTC, vol {vol_ratio:.1f}x, netto +{net_upside:.2f}%)",
        }

    if tracker:
        if float(bb_pos_pct or 0.5) <= 0.22 and net_mid_upside < 0.45:
            tracker.drop("low_net_mid_upside")
        elif fear_or_weak and rel_strength > 0:
            tracker.drop("fear_weak_rs_filtered")
        else:
            tracker.drop("no_catalyst_setup")
    return None
