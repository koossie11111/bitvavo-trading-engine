"""F.R.I.D.A.Y. Multi-Agent Trading Desk layer for Bitvavo TradingEngine."""
from datetime import datetime, timezone
import json
import re
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RiskGuardAgent:
    """Evaluates trade setups, size, drawdown, news risk, and issues veto/approval verdicts."""

    def __init__(self, engine, max_risk_pct_per_trade: float = 1.5, require_approval_above_eur: float = 25.0):
        self.engine = engine
        self.max_risk_pct_per_trade = float(max_risk_pct_per_trade)
        self.require_approval_above_eur = float(require_approval_above_eur)

    def evaluate_setup(self, market: str, side: str = "buy", notional_eur: Optional[float] = None, regime: str = "SCAN") -> Dict[str, Any]:
        market = str(market).upper().strip()
        side = str(side).lower().strip()
        reasons: List[str] = []
        veto = False

        if getattr(self.engine, "_get", lambda *_: "0")("halted") == "1":
            veto = True
            reasons.append("Daglimiet (hard stop) is actief")

        if getattr(self.engine, "_get", lambda *_: "0")("entries_paused") == "1" and side == "buy":
            veto = True
            reasons.append("Nieuwe instappen staan gepauzeerd door afwijkingsmonitor")

        open_trades = self.engine.open_trades() if hasattr(self.engine, "open_trades") else []
        max_pos = int(getattr(self.engine, "max_positions", 15))
        if side == "buy" and len(open_trades) >= max_pos:
            veto = True
            reasons.append(f"Maximum aantal open posities bereikt ({len(open_trades)}/{max_pos})")

        if side == "buy" and any(str(t.get("market", "")).upper() == market for t in open_trades):
            veto = True
            reasons.append(f"Al een open positie in {market} (geen dubbel bijkopen)")

        news_ctx = self.engine.get_news_overview() if hasattr(self.engine, "get_news_overview") else {}
        coin_risk = set(news_ctx.get("coin_risk") or [])
        if side == "buy" and market in coin_risk:
            veto = True
            reasons.append(f"Actief nieuws-risico gedetecteerd op {market}")
        if side == "buy" and bool(news_ctx.get("macro_risk_off")) and regime == "TREND":
            reasons.append("Macro risk-off actief: wees extra voorzichtig met TREND-instappen")

        sent = self.engine.get_sentiment_context() if hasattr(self.engine, "get_sentiment_context") else {}
        breadth = float(sent.get("breadth_pct") or 0.0)
        fng = int(sent.get("fng_score") or 50)
        if side == "buy" and breadth < 15.0 and regime == "TREND":
            veto = True
            reasons.append(f"Marktbreedte extreem laag ({breadth:.1f}%): TREND-instap geblokkeerd")

        if side == "buy" and fng <= 15:
            reasons.append(f"Extreme Fear actief (F&G {fng}): extra bevestiging vereist")

        eq = float(self.engine.equity() if hasattr(self.engine, "equity") else getattr(self.engine, "start_capital", 200.0))
        min_ord = float(getattr(self.engine, "min_order", 6.0))
        pos_pct = float(getattr(self.engine, "position_pct", 5.0))
        proposed_eur = float(notional_eur) if notional_eur is not None else max(min_ord, eq * pos_pct / 100.0)
        risk_pct_of_eq = (proposed_eur / eq * 100.0) if eq > 0 else 100.0

        if risk_pct_of_eq > self.max_risk_pct_per_trade * 4.0:
            veto = True
            reasons.append(f"Positieomvang (€{proposed_eur:.2f} / {risk_pct_of_eq:.1f}% equity) overschrijdt risicolimiet")

        requires_approval = (not veto) and (
            getattr(self.engine, "mode", "paper") == "live"
            or proposed_eur >= self.require_approval_above_eur
            or fng <= 20
            or breadth < 25.0
        )

        return {
            "agent": "RiskGuard",
            "market": market,
            "side": side,
            "approved": not veto,
            "veto": veto,
            "requires_approval": requires_approval,
            "proposed_eur": round(proposed_eur, 2),
            "fng_score": fng,
            "breadth_pct": breadth,
            "reasons": reasons or ["Alle risicocontroles doorstaan"],
        }


class WatchdogAgent:
    """Monitors system health, rate limits, stale signals, tight stops, and open positions."""

    def __init__(self, engine, tight_stop_pct: float = 0.30):
        self.engine = engine
        self.tight_stop_pct = float(tight_stop_pct)

    def run_check(self) -> Dict[str, Any]:
        issues: List[str] = []
        warnings: List[str] = []

        now = time.time()
        last_tick = float(getattr(self.engine, "_last_tick_ts", 0.0) or 0.0)
        fast_tick = float(getattr(self.engine, "fast_tick_sec", 1.5) or 1.5)
        if last_tick > 0 and (now - last_tick) > max(15.0, fast_tick * 10):
            warnings.append(f"Laatste live tick is {now - last_tick:.0f}s geleden")

        signals = getattr(self.engine, "last_signals", {}) or {}
        valid_sigs = [s for s in signals.values() if isinstance(s, dict) and "price" in s]
        if not valid_sigs:
            warnings.append("Nog geen verse markt-signalen beschikbaar in geheugen")

        halted = getattr(self.engine, "_get", lambda *_: "0")("halted") == "1"
        paused = getattr(self.engine, "_get", lambda *_: "0")("entries_paused") == "1"
        if halted:
            issues.append("Engine staat op HARD STOP (daglimiet geraakt)")
        if paused:
            warnings.append("Nieuwe instappen gepauzeerd door afwijkingsmonitor")

        open_trades = self.engine.open_trades() if hasattr(self.engine, "open_trades") else []
        tight_stops: List[Dict[str, Any]] = []
        for t in open_trades:
            mk = str(t.get("market", ""))
            sd = t.get("stop_dist_pct")
            sell_now = bool(t.get("sell_now"))
            if sell_now or (sd is not None and float(sd) <= self.tight_stop_pct):
                tight_stops.append({
                    "market": mk,
                    "stop_dist_pct": round(float(sd), 2) if sd is not None else None,
                    "sell_now": sell_now,
                    "pnl_eur": round(float(t.get("pnl_eur_now") or 0.0), 2),
                })

        if tight_stops:
            mk_list = ", ".join(x["market"] for x in tight_stops[:4])
            warnings.append(f"{len(tight_stops)} positie(s) op scherp bij stop ({mk_list})")

        return {
            "agent": "Watchdog",
            "checked_at": _now_iso(),
            "healthy": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "open_positions": len(open_trades),
            "scanned_markets": len(valid_sigs),
            "tight_stops": tight_stops,
        }


class FridayDesk:
    """Coordinates F.R.I.D.A.Y. specialist agents, approval queue, journal memory, and voice/text commands."""

    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.RLock()
        self.risk_guard = RiskGuardAgent(engine)
        self.watchdog = WatchdogAgent(engine)
        self._ensure_tables()

    def _conn(self):
        c = sqlite3.connect(self.engine.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        return c

    def _ensure_tables(self):
        with self.lock, self._conn() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS friday_proposals(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              created_at TEXT,
              action TEXT,
              market TEXT,
              notional_eur REAL,
              regime TEXT,
              rationale TEXT,
              risk_verdict TEXT,
              status TEXT,
              decided_at TEXT
            );
            CREATE TABLE IF NOT EXISTS friday_journal(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              created_at TEXT,
              command TEXT,
              agent_summary TEXT,
              outcome TEXT
            );
            """)

    def _log_journal(self, command: str, agent_summary: str, outcome: str):
        with self.lock, self._conn() as c:
            c.execute(
                "INSERT INTO friday_journal(created_at,command,agent_summary,outcome) VALUES(?,?,?,?)",
                (_now_iso(), str(command)[:300], str(agent_summary)[:1000], str(outcome)[:500]),
            )

    def _has_open_pending_for_market(self, market: str, side: str = "buy") -> bool:
        with self._conn() as c:
            row = c.execute(
                "SELECT id FROM friday_proposals WHERE market=? AND action=? AND status='pending' LIMIT 1",
                (market.upper().strip(), side.lower().strip()),
            ).fetchone()
        return row is not None

    def queue_trade_proposal(self, market: str, side: str = "buy", notional_eur: Optional[float] = None, regime: str = "MANUAL_PROPOSAL", rationale: str = "", skip_if_exists: bool = False) -> Dict[str, Any]:
        market = str(market).upper().strip()
        side = str(side).lower().strip()
        if skip_if_exists and self._has_open_pending_for_market(market, side):
            return {"proposal_id": None, "status": "duplicate", "market": market, "side": side, "risk": {"reasons": ["Staat al in wachtrij"]}}

        verdict = self.risk_guard.evaluate_setup(market, side=side, notional_eur=notional_eur, regime=regime)
        status = "vetoed" if verdict["veto"] else "pending"
        with self.lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO friday_proposals(created_at,action,market,notional_eur,regime,rationale,risk_verdict,status) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (
                    _now_iso(),
                    side,
                    market,
                    verdict["proposed_eur"],
                    regime,
                    rationale or f"F.R.I.D.A.Y. voorstel voor {side.upper()} {market}",
                    json.dumps(verdict),
                    status,
                ),
            )
            pid = cur.lastrowid
        return {"proposal_id": pid, "status": status, "market": market, "side": side, "risk": verdict}

    def sync_koop_signals_to_proposals(self, max_new: int = 3) -> List[Dict[str, Any]]:
        """Queues active KOOP signals as proposals when cautious mode applies so nothing buys blindly."""
        sent = self.engine.get_sentiment_context() if hasattr(self.engine, "get_sentiment_context") else {}
        fng = int(sent.get("fng_score") or 50)
        breadth = float(sent.get("breadth_pct") or 0.0)
        open_trades = self.engine.open_trades() if hasattr(self.engine, "open_trades") else []
        max_pos = int(getattr(self.engine, "max_positions", 15))
        open_markets = {str(t.get("market", "")).upper() for t in open_trades}

        cautious = (fng <= 20) or (breadth < 25.0) or (len(open_trades) >= max_pos - 1)
        if not cautious:
            return []

        signals = getattr(self.engine, "last_signals", {}) or {}
        created: List[Dict[str, Any]] = []
        for mk, sig in signals.items():
            if len(created) >= max_new:
                break
            if not isinstance(sig, dict) or sig.get("signal") != "KOOP":
                continue
            mk_up = str(mk).upper()
            if mk_up in open_markets or self._has_open_pending_for_market(mk_up, "buy"):
                continue
            res = self.queue_trade_proposal(
                market=mk_up,
                side="buy",
                regime=str(sig.get("regime") or "SCAN_KOOP"),
                rationale=f"Auto-setup ({sig.get('regime', '-')}, RSI {sig.get('rsi', '-')}) — {sig.get('reason', '')}",
                skip_if_exists=True,
            )
            if res.get("status") == "pending":
                created.append(res)
        return created

    def list_proposals(self, status: Optional[str] = "pending") -> List[Dict[str, Any]]:
        with self._conn() as c:
            if status:
                rows = c.execute(
                    "SELECT * FROM friday_proposals WHERE status=? ORDER BY id DESC LIMIT 25",
                    (status,),
                ).fetchall()
            else:
                rows = c.execute("SELECT * FROM friday_proposals ORDER BY id DESC LIMIT 25").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["risk_verdict"] = json.loads(d.get("risk_verdict") or "{}")
            except Exception:
                pass
            out.append(d)
        return out

    def decide_proposal(self, proposal_id: int, approve: bool) -> Dict[str, Any]:
        with self.lock, self._conn() as c:
            row = c.execute("SELECT * FROM friday_proposals WHERE id=?", (int(proposal_id),)).fetchone()
            if not row:
                raise ValueError(f"Voorstel #{proposal_id} niet gevonden")
            prop = dict(row)
            if prop["status"] != "pending":
                return {"proposal_id": int(proposal_id), "status": prop["status"], "message": "Voorstel was al afgehandeld"}

            if not approve:
                c.execute(
                    "UPDATE friday_proposals SET status='rejected', decided_at=? WHERE id=?",
                    (_now_iso(), int(proposal_id)),
                )
                return {"proposal_id": int(proposal_id), "status": "rejected", "market": prop["market"]}

            verdict = self.risk_guard.evaluate_setup(
                prop["market"], side=prop["action"], notional_eur=prop["notional_eur"], regime=prop["regime"]
            )
            if verdict["veto"]:
                c.execute(
                    "UPDATE friday_proposals SET status='vetoed', decided_at=? WHERE id=?",
                    (_now_iso(), int(proposal_id)),
                )
                return {"proposal_id": int(proposal_id), "status": "vetoed", "reasons": verdict["reasons"]}

            if prop["action"] == "buy":
                res = self.engine.manual_buy(prop["market"])
            else:
                res = self.engine.manual_sell(prop["market"])

            c.execute(
                "UPDATE friday_proposals SET status='executed', decided_at=? WHERE id=?",
                (_now_iso(), int(proposal_id)),
            )
            return {"proposal_id": int(proposal_id), "status": "executed", "result": res}

    def run_desk_brief(self, trigger_scan: bool = False, sync_signals: bool = False) -> Dict[str, Any]:
        if trigger_scan and hasattr(self.engine, "start_background_scan"):
            self.engine.start_background_scan(source="friday_desk")

        if sync_signals:
            try:
                self.sync_koop_signals_to_proposals(max_new=3)
            except Exception:
                pass

        sent = self.engine.get_sentiment_context() if hasattr(self.engine, "get_sentiment_context") else {}
        news = self.engine.get_news_overview() if hasattr(self.engine, "get_news_overview") else {}
        wd = self.watchdog.run_check()
        open_trades = self.engine.open_trades() if hasattr(self.engine, "open_trades") else []
        pending = self.list_proposals("pending")

        signals = getattr(self.engine, "last_signals", {}) or {}
        top_setups = []
        for mk, sig in signals.items():
            if isinstance(sig, dict) and sig.get("signal") == "KOOP":
                top_setups.append({
                    "market": mk,
                    "price": sig.get("price"),
                    "regime": sig.get("regime"),
                    "rsi": sig.get("rsi"),
                    "reason": sig.get("reason"),
                })

        return {
            "desk": "F.R.I.D.A.Y.",
            "timestamp": _now_iso(),
            "mode": getattr(self.engine, "mode", "paper"),
            "sentiment": {
                "fng": f"{sent.get('fng_score', 50)} ({sent.get('fng_label', 'Neutral')})",
                "breadth_pct": sent.get("breadth_pct", 0.0),
                "stance": sent.get("stance", ""),
            },
            "news": {
                "macro_risk_off": bool(news.get("macro_risk_off")),
                "coin_risk": news.get("coin_risk", []),
            },
            "watchdog": wd,
            "open_positions": len(open_trades),
            "pending_proposals": len(pending),
            "active_koop_setups": top_setups[:5],
        }

    def handle_command(self, text: str) -> Dict[str, Any]:
        raw = (text or "").strip()
        low = raw.lower()
        if not raw:
            return {"ok": False, "reply": "Geef een commando op, bijvoorbeeld: 'status', 'scan', 'pauzeer' of 'hervat'."}

        if any(k in low for k in ("scan", "zoek setups", "markten")):
            started = self.engine.start_background_scan(source="friday_cmd") if hasattr(self.engine, "start_background_scan") else False
            brief = self.run_desk_brief(trigger_scan=False, sync_signals=False)
            reply = (
                f"F.R.I.D.A.Y. scan {'gestart' if started else 'draait al of staat klaar'}. "
                f"Markt: F&G {brief['sentiment']['fng']}, breedte {brief['sentiment']['breadth_pct']}%, "
                f"open posities: {brief['open_positions']}, open voorstellen: {brief['pending_proposals']}."
            )
            self._log_journal(raw, json.dumps(brief), reply)
            return {"ok": True, "action": "scan", "reply": reply, "brief": brief}

        if any(k in low for k in ("pauzeer", "stop nieuwe", "kill")):
            if hasattr(self.engine, "_set"):
                self.engine._set("entries_paused", "1")
            reply = "Nieuwe instappen gepauzeerd door F.R.I.D.A.Y. RiskGuard."
            self._log_journal(raw, "entries_paused=1", reply)
            return {"ok": True, "action": "pause_entries", "reply": reply}

        if any(k in low for k in ("hervat", "resume", "ga weer aan")):
            res = self.engine.resume_entries() if hasattr(self.engine, "resume_entries") else {"entries_paused": False}
            reply = "Nieuwe instappen weer hervat."
            self._log_journal(raw, json.dumps(res), reply)
            return {"ok": True, "action": "resume_entries", "reply": reply, "result": res}

        if any(k in low for k in ("stops", "verkoop", "risico")):
            wd = self.watchdog.run_check()
            tight = wd.get("tight_stops") or []
            if not tight:
                reply = "Geen posities staan momenteel op scherp bij hun stop-loss."
            else:
                parts = [f"{x['market']} ({x['stop_dist_pct']}% ruimte, €{x['pnl_eur']:+.2f})" for x in tight]
                reply = f"Let op, {len(tight)} posities dicht bij stop: " + ", ".join(parts) + "."
            self._log_journal(raw, json.dumps(wd), reply)
            return {"ok": True, "action": "check_stops", "reply": reply, "watchdog": wd}

        m_app = re.search(r"(?:keur goed|approve|bevestig)\s*#?(\d+)", low)
        if m_app:
            pid = int(m_app.group(1))
            res = self.decide_proposal(pid, approve=True)
            reply = f"Voorstel #{pid} verwerkt -> status: {res.get('status')}."
            self._log_journal(raw, json.dumps(res), reply)
            return {"ok": True, "action": "approve_proposal", "reply": reply, "result": res}

        m_rej = re.search(r"(?:wijs af|reject|weiger)\s*#?(\d+)", low)
        if m_rej:
            pid = int(m_rej.group(1))
            res = self.decide_proposal(pid, approve=False)
            reply = f"Voorstel #{pid} afgewezen."
            self._log_journal(raw, json.dumps(res), reply)
            return {"ok": True, "action": "reject_proposal", "reply": reply, "result": res}

        m_prop = re.search(r"(?:voorstel|proposal|koop)\s+([a-z0-9]+-[a-z0-9]+)(?:\s+(\d+(?:[.,]\d+)?))?", low)
        if m_prop:
            mk = m_prop.group(1).upper()
            amt = float(m_prop.group(2).replace(",", ".")) if m_prop.group(2) else None
            res = self.queue_trade_proposal(mk, side="buy", notional_eur=amt, regime="FRIDAY_VOICE")
            reply = (
                f"Voorstel #{res['proposal_id']} voor {mk} (€{res['risk']['proposed_eur']:.2f}) "
                f"geplaatst met status '{res['status']}': {', '.join(res['risk']['reasons'])}."
            )
            self._log_journal(raw, json.dumps(res), reply)
            return {"ok": True, "action": "queue_proposal", "reply": reply, "result": res}

        brief = self.run_desk_brief(trigger_scan=False)
        tight_cnt = len(brief["watchdog"].get("tight_stops") or [])
        reply = (
            f"F.R.I.D.A.Y. ({brief['mode']}): {brief['open_positions']} open posities "
            f"({tight_cnt} dicht bij stop), {brief['pending_proposals']} voorstellen in wachtrij, "
            f"F&G {brief['sentiment']['fng']}, breedte {brief['sentiment']['breadth_pct']}%."
        )
        self._log_journal(raw, json.dumps(brief), reply)
        return {"ok": True, "action": "status", "reply": reply, "brief": brief}
