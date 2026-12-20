"""Pariteitstest v2: vergelijkt gesloten trades op mode + strategie met simulate_portfolio_v2."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json

from engine import TradingEngine, simulate_portfolio_v2


def _iso_to_ms(ts_str: str) -> int:
    dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def main():
    parser = argparse.ArgumentParser(description="Pariteitstest trades vs V2-simulatie")
    parser.add_argument("--bars", type=int, default=4000, help="Aantal 15m bars voor bundle")
    parser.add_argument("--limit", type=int, default=200, help="Max aantal recente gesloten trades")
    parser.add_argument("--mode", type=str, default="paper", choices=("paper", "live"), help="Handelsmodus")
    args = parser.parse_args()

    eng = TradingEngine()
    active_ver, p = eng.active_strategy()
    with eng._conn() as c:
        rows = [
            dict(r)
            for r in c.execute(
                "SELECT * FROM trades WHERE status='closed' AND mode=? "
                "AND opened_at IS NOT NULL AND closed_at IS NOT NULL ORDER BY id DESC LIMIT ?",
                (args.mode, args.limit),
            ).fetchall()
        ]
    if not rows:
        print(f"Geen gesloten {args.mode}-trades gevonden om tegen te vergelijken.")
        return

    rows.reverse()
    start_ms = min(_iso_to_ms(r["opened_at"]) for r in rows)
    end_ms = max(_iso_to_ms(r["closed_at"]) for r in rows) + 900_000
    paper_pnls = [float(r.get("pnl_eur") or 0.0) for r in rows]
    paper_wins = sum(1 for x in paper_pnls if x > 0.0)
    paper_avg = sum(paper_pnls) / len(paper_pnls)
    paper_exits: dict[str, int] = {}
    for r in rows:
        rk = str(r.get("reason") or "onbekend")
        paper_exits[rk] = paper_exits.get(rk, 0) + 1

    bundle = eng._backtest_bundle(bars=args.bars)
    sim_res = simulate_portfolio_v2(
        bundle["pm"], p,
        capital=eng.start_capital, size_pct=eng.position_pct, max_positions=eng.max_positions,
        min_order=eng.min_order, start_ts=start_ms, end_ts=end_ms,
        cooldown_sec=eng.coin_stop_cooldown_sec, return_trades=True, return_exits=True,
    )
    sim_pnls = sim_res.get("trade_pnls") or []
    sim_avg = (sum(sim_pnls) / len(sim_pnls)) if sim_pnls else 0.0

    print(f"=== PARITEITSTEST {args.mode.upper()} (actieve v{active_ver}) VS SIM ===")
    print(f"Venster: {rows[0]['opened_at']} -> {rows[-1]['closed_at']} ({len(rows)} trades)")
    print(f"Trades : {args.mode}={len(rows)} | sim={sim_res.get('trades', 0)}")
    print(f"Winrate: {args.mode}={paper_wins / len(rows) * 100:.1f}% | sim={sim_res.get('win_rate', 0.0):.1f}%")
    print(f"Gem PnL: {args.mode}=€{paper_avg:+.4f} | sim=€{sim_avg:+.4f} (tot sim €{sim_res.get('net_pnl_eur', 0.0):+.2f})")
    print(f"Exits {args.mode}:", json.dumps(paper_exits, sort_keys=True))
    print("Exits sim  :", json.dumps(sim_res.get("exit_reasons", {}), sort_keys=True))


if __name__ == "__main__":
    main()
