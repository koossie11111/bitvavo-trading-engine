import tempfile
import unittest
from pathlib import Path

from bitvavo_execution_bridge import evaluate_execution, sync_engine_cash_eur
from friday_desk import FridayDesk


class DummyEngine:
    def __init__(self, db_path: str, mode: str = "paper", cash_val: float = 200.0):
        self.db_path = db_path
        self.mode = mode
        self._cash = cash_val
        self.start_capital = cash_val
        self.min_order = 6.0
        self.position_pct = 5.0
        self.max_positions = 15
        self._last_tick_ts = 0.0
        self.fast_tick_sec = 1.5
        self.last_signals = {}
        self._open = []

    def cash(self) -> float:
        return self._cash

    def equity(self, prices=None) -> float:
        return self._cash

    def open_trades(self):
        return list(self._open)

    def _get(self, key, default="0"):
        return default

    def get_news_overview(self):
        return {"coin_risk": [], "macro_risk_off": False}

    def get_sentiment_context(self):
        return {"fng_score": 55, "breadth_pct": 60.0, "stance": "Neutraal"}


class TestExecutionBridge(unittest.TestCase):
    def test_sync_cash_paper_and_live_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "test.db")
            eng = DummyEngine(db, mode="paper", cash_val=123.45)
            self.assertAlmostEqual(sync_engine_cash_eur(eng), 123.45)
            self.assertAlmostEqual(eng.cash_eur, 123.45)

            eng.mode = "live"
            self.assertAlmostEqual(sync_engine_cash_eur(eng, live_eur=88.50), 88.50)
            self.assertAlmostEqual(eng.cash_eur, 88.50)

    def test_insufficient_cash_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "test.db")
            eng = DummyEngine(db, mode="paper", cash_val=3.0)
            desk = FridayDesk(eng)
            res = evaluate_execution(eng, desk, "BTC-EUR", proposal_cooldown_sec=0)
            self.assertEqual(res["action"], "skip")

    def test_idempotent_proposal_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "test.db")
            eng = DummyEngine(db, mode="live", cash_val=250.0)
            desk = FridayDesk(eng)
            r1 = evaluate_execution(eng, desk, "SOL-EUR", proposal_cooldown_sec=0)
            r2 = evaluate_execution(eng, desk, "SOL-EUR", proposal_cooldown_sec=0)
            self.assertEqual(r1["action"], "queued_proposal")
            self.assertEqual(r2["action"], "duplicate")


if __name__ == "__main__":
    unittest.main()
