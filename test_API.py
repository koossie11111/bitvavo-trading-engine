"""API-test: jouw FastAPI-app.py met de nieuwe engine (beveiliging en Evolution-endpoints).

Draaien (in de projectmap):  python -m unittest test_api -v
Gebruikt je echte friday_desk.py als die er is; anders een kleine testdouble. Slaat over zonder fastapi/httpx.
"""
import os
import sys
import tempfile
import time
import types
import unittest

os.environ.update({"DB_PATH": os.path.join(tempfile.mkdtemp(), "t.db"), "TRADING_MODE": "paper",
                   "AUTO_EVOLVE_ENABLED": "false", "API_TOKEN": "geheim", "PROTECT_READS": "true"})
try:
    from fastapi.testclient import TestClient
    HAVE = True
except Exception:  # fastapi/httpx niet geïnstalleerd
    HAVE = False
if HAVE:
    try:
        import friday_desk  # noqa: F401
    except ImportError:
        stub = types.ModuleType("friday_desk")

        class FridayDesk:
            def __init__(self, engine):
                self.engine = engine

            def run_desk_brief(self, trigger_scan=False, sync_signals=False):
                return {}

            def list_proposals(self, status="pending"):
                return []
        stub.FridayDesk = FridayDesk
        sys.modules["friday_desk"] = stub
    import app as webapp

H = {"x-api-key": "geheim"}


@unittest.skipUnless(HAVE, "fastapi/httpx niet geïnstalleerd")
class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import random
        cls.c = TestClient(webapp.app)
        e = webapp.engine
        day = 86400_000
        ts = np.arange(1_700_000_000_000, 1_700_000_000_000 + 80 * day, 15 * 60_000, dtype="float64")
        pm = {"ts": ts, "mat": np.zeros((len(ts), 2)), "markets": ["ADA-EUR"]}
        e._backtest_bundle = lambda bars=None: {"pm": pm, "ts": time.time(), "bars": len(ts), "markets": ["ADA-EUR"]}

        def sim(pm_, p, a=None, b=None, mult=1.0, trades=False):
            rnd = random.Random(int(float(p["atr_stop"]) * 10) * 1000 + int((a or 0) // day))
            net = rnd.gauss(0.1, 1.0) * (((b - a) / day) / 30) ** 0.5
            res = {"trades": 40, "win_rate": 50.0, "max_dd_pct": -2.0, "profit_factor": 1.2, "net_pnl_eur": net,
                   "net_pnl_pct": net}
            if trades:
                res["trade_pnls"] = [rnd.gauss(0.05, 1.0) for _ in range(40)]
            return res
        e._sim = sim

    def test_app_importeert_en_gebruikt_nieuwe_engine(self):
        self.assertIsNotNone(webapp.engine.evolver)
        self.assertEqual(self.c.get("/healthz").status_code, 200)

    def test_endpoints_zijn_beveiligd(self):
        self.assertEqual(self.c.get("/api/evolution/state").status_code, 401)
        self.assertEqual(self.c.post("/api/evolution/run", json={}).status_code, 401)

    def test_status_bevat_evolution(self):
        r = self.c.get("/api/status", headers=H)
        self.assertEqual(r.status_code, 200)
        self.assertIn("evolution", r.json())
        self.assertIn("recon_blocked", r.json())

    def test_ongeldige_invoer_wordt_geweigerd(self):
        self.assertEqual(self.c.post("/api/evolution/run", json={"population": 3}, headers=H).status_code, 422)
        self.assertEqual(self.c.post("/api/evolution/run", json={"generations": 99}, headers=H).status_code, 422)

    def test_run_start_op_achtergrond_en_status_volgt(self):
        before = self.c.get("/api/evolution/state", headers=H).json()["runs"]
        r = self.c.post("/api/evolution/run", json={"population": 10, "generations": 2, "time_budget": 30,
                                                    "promote": False, "seed": 1}, headers=H)
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["started"])
        for _ in range(80):
            time.sleep(0.25)
            if not webapp.engine.is_evolving:
                break
        st = self.c.get("/api/evolution/state", headers=H).json()
        self.assertEqual(st["runs"], before + 1)
        self.assertFalse(st["running"])

    def test_tweede_start_tijdens_een_run_wordt_geweigerd(self):
        webapp.engine._evolve_running = True
        try:
            r = self.c.post("/api/evolution/run", json={}, headers=H)
            self.assertEqual(r.status_code, 200)
            self.assertFalse(r.json()["started"])
        finally:
            webapp.engine._evolve_running = False


if __name__ == "__main__":
    unittest.main(verbosity=2)
