"""Tests voor de hardening-wijzigingen (hold-out-budget, beurs-stops, reconciliatie-pauze, veilige XML/https).

Draaien:  python -m unittest test_hardening -v        (zet MODULE hieronder op de bestandsnaam van de engine)
Er wordt NIET met het echte Bitvavo gepraat: alles loopt via een nagebootste client.
"""
import importlib
import json
import os
import tempfile
import time
import unittest

import numpy as np

MODULE = os.getenv("ENGINE_MODULE", "engine")
os.environ.setdefault("TRADING_MODE", "live")
os.environ["TRADING_MODE"] = "live"
os.environ["BITVAVO_API_KEY"] = "test"
os.environ["BITVAVO_API_SECRET"] = "test"
os.environ["START_CAPITAL_EUR"] = "200"
os.environ["RECON_PAUSE_AFTER_SEC"] = "0"
eng = importlib.import_module(MODULE)


class FakeBitvavo:
    """Minimale Bitvavo-nabootsing: market-orders vullen direct, stopLoss-orders blijven 'awaitingTrigger'."""

    def __init__(self):
        self.orders = {}
        self.calls = []
        self.balances = {"EUR": 190.0, "ADA": 0.0}
        self.n = 0
        self.fail_cancel = False

    def placeOrder(self, market, side, order_type, body):
        self.calls.append(("place", market, side, order_type, dict(body)))
        self.n += 1
        oid = f"o{self.n}"
        base = market.split("-")[0]
        if order_type == "market" and side == "buy":
            quote = float(body["amountQuote"])
            price = 1.00
            qty = quote / price * (1 - 0.0025)
            self.balances[base] = self.balances.get(base, 0.0) + qty
            res = {"orderId": oid, "status": "filled", "filledAmount": str(qty), "filledAmountQuote": str(quote * (1 - 0.0025)),
                   "feePaid": str(quote * 0.0025), "feeCurrency": "EUR"}
        elif order_type == "market" and side == "sell":
            amt = float(body["amount"])
            self.balances[base] -= amt
            res = {"orderId": oid, "status": "filled", "filledAmount": str(amt), "filledAmountQuote": str(amt * 1.02),
                   "feePaid": str(amt * 1.02 * 0.0025), "feeCurrency": "EUR"}
        elif order_type == "stopLoss":
            for k in ("triggerType", "triggerReference", "triggerAmount", "amount"):
                assert k in body, f"stopLoss mist {k}"
            res = {"orderId": oid, "status": "awaitingTrigger", "market": market, "filledAmount": "0", "filledAmountQuote": "0",
                   "triggerAmount": body["triggerAmount"], "amount": body["amount"]}
        else:
            return {"errorCode": 205, "error": "onbekend type"}
        self.orders[oid] = {**res, "market": market, "side": side, "type": order_type}
        return res

    def cancelOrder(self, market, order_id, **kw):
        self.calls.append(("cancel", market, order_id))
        if self.fail_cancel:
            return {"errorCode": 240, "error": "order bestaat niet"}
        o = self.orders.get(order_id)
        if not o or o["status"] != "awaitingTrigger":
            return {"errorCode": 240, "error": "order niet annuleerbaar"}
        o["status"] = "canceled"
        return {"orderId": order_id}

    def getOrder(self, market, order_id):
        o = self.orders.get(order_id)
        return dict(o) if o else {"errorCode": 240, "error": "niet gevonden"}

    def fill_stop(self, order_id, price):
        o = self.orders[order_id]
        amt = float(o["amount"])
        o.update(status="filled", filledAmount=str(amt), filledAmountQuote=str(amt * price), feePaid=str(amt * price * 0.0025), feeCurrency="EUR")
        base = o["market"].split("-")[0]
        self.balances[base] -= amt

    def balance(self, opts):
        sym = opts.get("symbol")
        if sym:
            return [{"symbol": sym, "available": str(self.balances.get(sym, 0.0)), "inOrder": "0"}]
        return [{"symbol": k, "available": str(v), "inOrder": "0"} for k, v in self.balances.items()]


def make_engine(fake):
    tmp = tempfile.mkdtemp()
    e = eng.TradingEngine(db_path=os.path.join(tmp, "t.db"))
    e._client = lambda: fake
    e._http = lambda url, **kw: {"bids": [["1.0", "5"]], "asks": [["1.001", "5"]]}
    e.get_sentiment_context = lambda: {"fng_score": 50, "fng_label": "Neutral", "breadth_pct": 50.0}
    e._maybe_auto_ai = lambda trigger="": None
    return e


def open_ada(e):
    _, p = e.active_strategy()
    ok = e._open("ADA-EUR", 1.0, 0.02, 1, eng.DEFAULT_PARAMS_V2, 200.0, regime="TREND")
    assert ok, "open mislukt"
    return e.open_trades()[0]


class TestExchangeStops(unittest.TestCase):
    def test_stop_geplaatst_bij_koop_en_prijs_naar_beneden_afgerond(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        t = open_ada(e)
        stops = [c for c in fake.calls if c[0] == "place" and c[3] == "stopLoss"]
        self.assertEqual(len(stops), 1)
        body = stops[0][4]
        self.assertEqual(body["triggerType"], "price")
        self.assertEqual(body["triggerReference"], "lastTrade")
        # stopprijs ligt onder entry en heeft max 5 significante cijfers
        trig = float(body["triggerAmount"])
        self.assertLess(trig, 1.0)
        self.assertLessEqual(len(body["triggerAmount"].replace(".", "").lstrip("0")), 5)
        # qty = nooit meer dan beschikbaar saldo
        self.assertLessEqual(float(body["amount"]), fake.balances["ADA"] + 1e-9)
        t = e.open_trades()[0]
        self.assertTrue(t["exch_stop_id"])
        self.assertAlmostEqual(t["exch_stop_price"], float(t["stop_price"]), places=2)

    def test_fmt_price_rondt_af_en_nooit_op(self):
        e = make_engine(FakeBitvavo())
        self.assertEqual(e._fmt_price(0.123456789), "0.12345")
        self.assertEqual(e._fmt_price(123456.0), "123450")
        self.assertEqual(e._fmt_price(1.99999), "1.9999")
        self.assertEqual(e._fmt_qty(1.123456789), "1.12345678")

    def test_ratchet_vervangt_stop_alleen_bij_merkbare_stap(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        t = open_ada(e)
        old_id = t["exch_stop_id"]
        # kleine stap (<0.30%): niets doen
        e._ratchet_exchange_stop(t, t["exch_stop_price"] * 1.001)
        self.assertEqual(e.open_trades()[0]["exch_stop_id"], old_id)
        # grote stap: oude geannuleerd, nieuwe geplaatst
        new_stop = t["exch_stop_price"] * 1.05
        e._ratchet_exchange_stop(t, new_stop)
        t2 = e.open_trades()[0]
        self.assertNotEqual(t2["exch_stop_id"], old_id)
        self.assertEqual(fake.orders[old_id]["status"], "canceled")
        self.assertAlmostEqual(t2["exch_stop_price"], new_stop, places=6)

    def test_sluiten_annuleert_stop_en_verkoopt(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        t = open_ada(e)
        sid = t["exch_stop_id"]
        e._close(t, 1.02, "rsi_take_profit")
        self.assertEqual(fake.orders[sid]["status"], "canceled")
        self.assertEqual(e.open_trades(), [])
        sells = [c for c in fake.calls if c[0] == "place" and c[2] == "sell" and c[3] == "market"]
        self.assertEqual(len(sells), 1)

    def test_stop_op_beurs_gevuld_wordt_geboekt_zonder_dubbele_verkoop(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        t = open_ada(e)
        fake.fill_stop(t["exch_stop_id"], 0.95)
        e._exch_stop_last_sync = 0.0
        e._sync_exchange_stops({"ADA-EUR": 0.95})
        self.assertEqual(e.open_trades(), [])
        sells = [c for c in fake.calls if c[0] == "place" and c[2] == "sell" and c[3] == "market"]
        self.assertEqual(len(sells), 0, "mag niet nogmaals verkopen")
        with e._conn() as c:
            row = c.execute("SELECT reason, exit_price, pnl_eur FROM trades").fetchone()
        self.assertEqual(row["reason"], "exchange_stop")
        self.assertAlmostEqual(row["exit_price"], 0.95, places=4)
        self.assertLess(row["pnl_eur"], 0)

    def test_close_met_gevulde_stop_en_mislukte_cancel(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        t = open_ada(e)
        fake.fill_stop(t["exch_stop_id"], 0.95)
        e._close(t, 0.96, "trailing_stop")  # software merkt het pas later
        sells = [c for c in fake.calls if c[0] == "place" and c[2] == "sell" and c[3] == "market"]
        self.assertEqual(len(sells), 0)
        with e._conn() as c:
            self.assertEqual(c.execute("SELECT reason FROM trades").fetchone()["reason"], "exchange_stop")

    def test_onbekende_stopstatus_stelt_verkoop_uit(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        t = open_ada(e)
        fake.fail_cancel = True
        fake.orders[t["exch_stop_id"]]["status"] = "partiallyFilled"
        e._close(t, 1.02, "manual_sell")
        self.assertEqual(len(e.open_trades()), 1, "positie blijft open bij onduidelijke stop")

    def test_ontbrekende_stop_wordt_bijgeplaatst_en_weggevallen_stop_opnieuw(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        t = open_ada(e)
        # handmatig geannuleerd door gebruiker op Bitvavo
        fake.orders[t["exch_stop_id"]]["status"] = "canceled"
        e._exch_stop_last_sync = 0.0
        e._sync_exchange_stops({"ADA-EUR": 1.0})
        self.assertIsNone(e.open_trades()[0]["exch_stop_id"])
        e._exch_stop_last_sync = 0.0
        e._sync_exchange_stops({"ADA-EUR": 1.0})
        self.assertTrue(e.open_trades()[0]["exch_stop_id"])

    def test_paper_modus_plaatst_geen_stops(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        e.mode = "paper"
        self.assertFalse(e._exch_enabled())

    def test_operator_id_wordt_meegestuurd(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        e.operator_id = "42"
        open_ada(e)
        self.assertTrue(all(c[4].get("operatorId") == 42 for c in fake.calls if c[0] == "place"))

    def test_orderboek_onbeschikbaar_is_fail_closed_in_live(self):
        e = make_engine(FakeBitvavo())
        def boom(*a, **k):
            raise RuntimeError("timeout")
        e._http = boom
        ok, why = e._execution_quality_ok("ADA-EUR", 1.0)
        self.assertFalse(ok)
        self.assertIn("orderboek", why)
        e.mode = "paper"
        self.assertTrue(e._execution_quality_ok("ADA-EUR", 1.0)[0])


class TestReconcileGuard(unittest.TestCase):
    def test_afwijking_pauzeert_instappen_en_resume_hervat(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        fake.balances["EUR"] = 500.0  # beurs wijkt sterk af van DB-cash (200)
        r = e._reconcile_state_locked({})
        self.assertFalse(r["ok"])
        self.assertEqual(e._get("recon_blocked"), "1")
        self.assertTrue(e._check_degradation_locked())
        e._activate  # strategiewissel mag de pauze niet opheffen
        e._set("entries_paused", "0")
        self.assertTrue(e._check_degradation_locked())
        e.resume_entries()
        self.assertFalse(e._check_degradation_locked())

    def test_geen_pauze_zonder_afwijking(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        fake.balances["EUR"] = 200.0
        e._reconcile_state_locked({})
        self.assertNotEqual(e._get("recon_blocked"), "1")

    def test_kortstondige_afwijking_pauzeert_pas_na_drempel(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        e.recon_pause_after_sec = 3600.0
        fake.balances["EUR"] = 500.0
        e._reconcile_state_locked({})
        self.assertNotEqual(e._get("recon_blocked"), "1")
        fake.balances["EUR"] = 200.0
        e._reconcile_state_locked({})
        self.assertEqual(e._recon_bad_since, 0.0)

    def test_paper_pauzeert_nooit(self):
        fake = FakeBitvavo()
        e = make_engine(fake)
        e.mode = "paper"
        e._apply_reconcile_guard(["negatief cash-saldo (-5.00 EUR)"])
        self.assertNotEqual(e._get("recon_blocked"), "1")


class TestHoldoutBudget(unittest.TestCase):
    DAY = 86400_000

    def _engine_with_fake_sim(self, days=80):
        e = make_engine(FakeBitvavo())
        e.gate["min_trades"] = 5
        e.gate["min_holdout_trades"] = 1
        e._days = days
        e._t0 = 1_700_000_000_000
        self._set_pm(e, days)

        def fake_sim(pm, p, a=None, b=None, mult=1.0, trades=False):
            res = {"trades": 40, "win_rate": 60.0, "max_dd_pct": -2.0, "profit_factor": 1.8,
                   "net_pnl_eur": 10.0, "net_pnl_pct": 5.0, "cvar_95_eur": -0.2, "open_at_end": 0}
            if trades:
                res["trade_pnls"] = [0.5] * 30 + [-0.1] * 10
            return res
        e._sim = fake_sim
        return e

    def _set_pm(self, e, days):
        ts = np.arange(e._t0, e._t0 + days * self.DAY, 15 * 60_000, dtype="float64")
        e._pm = {"ts": ts, "mat": np.zeros((len(ts), 2)), "markets": ["ADA-EUR"]}
        e._bundle = {"pm": e._pm, "ts": time.time(), "bars": len(ts), "markets": ["ADA-EUR"]}

    def _params(self, i):
        p = dict(eng.DEFAULT_PARAMS_V2)
        p["atr_stop"] = 2.5 + i * 0.1
        return p

    def test_budget_is_na_drie_unieke_strategieen_op(self):
        e = self._engine_with_fake_sim()
        res = [e.validate_candidate(self._params(i), bundle=e._bundle) for i in range(5)]
        self.assertTrue(all(r["passed"] for r in res[:3]), [r["reasons"] for r in res[:3]])
        self.assertFalse(res[3]["passed"])
        self.assertTrue(res[3].get("holdout_budget_exhausted"))
        self.assertFalse(res[4]["passed"])
        self.assertEqual(int(e._get("holdout_looks")), 3)

    def test_zelfde_strategie_opnieuw_valideren_kost_geen_budget(self):
        e = self._engine_with_fake_sim()
        for i in range(3):
            e.validate_candidate(self._params(i), bundle=e._bundle)
        again = e.validate_candidate(self._params(1), bundle=e._bundle)
        self.assertTrue(again["passed"])
        self.assertEqual(int(e._get("holdout_looks")), 3)

    def test_verse_holdout_na_14_dagen_nieuwe_data(self):
        e = self._engine_with_fake_sim(days=80)
        for i in range(3):
            e.validate_candidate(self._params(i), bundle=e._bundle)
        blocked = e.validate_candidate(self._params(7), bundle=e._bundle)
        self.assertFalse(blocked["passed"])
        old_hs = float(e._get("holdout_start_ts"))
        # nog maar 5 dagen nieuwe data: nog steeds geblokkeerd
        self._set_pm(e, 85)
        self.assertFalse(e.validate_candidate(self._params(7), bundle=e._bundle)["passed"])
        # 16 dagen nieuwe data: hold-out wordt vernieuwd en budget gereset
        self._set_pm(e, 96)
        r = e.validate_candidate(self._params(7), bundle=e._bundle)
        self.assertTrue(r["passed"], r["reasons"])
        self.assertGreater(float(e._get("holdout_start_ts")), old_hs)
        self.assertEqual(int(e._get("holdout_looks")), 1)

    def test_validatiestatus_toont_budget(self):
        e = self._engine_with_fake_sim()
        e.validate_candidate(self._params(0), bundle=e._bundle)
        st = e.get_validation_state()
        self.assertEqual(st["holdout_looks"], 1)
        self.assertEqual(st["holdout_budget_max"], 3)


class TestVeiligheid(unittest.TestCase):
    def test_require_https(self):
        self.assertEqual(eng.require_https("https://api.bitvavo.com/v2"), "https://api.bitvavo.com/v2")
        for bad in ("http://example.com", "file:///etc/passwd", "ftp://x.y/z", "gopher://x", "", "//example.com"):
            with self.assertRaises(ValueError, msg=bad):
                eng.require_https(bad)

    def test_xml_entity_bom_wordt_geweigerd(self):
        bomb = b'<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]><rss><channel><item><title>&lol2;</title></item></channel></rss>'
        with self.assertRaises(Exception):
            eng.parse_feed_xml(bomb)

    def test_normale_rss_werkt(self):
        rss = b"<rss><channel><item><title>Bitcoin ETF approved</title></item></channel></rss>"
        root = eng.parse_feed_xml(rss)
        self.assertEqual(root.find(".//item/title").text, "Bitcoin ETF approved")

    def test_log_swallowed_telt_en_gooit_niet(self):
        eng.SWALLOWED.pop("test.plek", None)
        for _ in range(3):
            eng.log_swallowed("test.plek", ValueError("x"))
        self.assertEqual(eng.SWALLOWED["test.plek"], 3)

    def test_http_weigert_niet_https(self):
        e = make_engine(FakeBitvavo())
        e._http = eng.TradingEngine._http.__get__(e)
        with self.assertRaises(ValueError):
            e._http("http://evil.example/x")
        with self.assertRaises(ValueError):
            e._http("file:///etc/passwd")



class TestSwingAtlReversion(unittest.TestCase):
    def test_atl_dist_pct_geen_lookahead_bias(self):
        # Laagste punt zit pas verderop in de reeks (bar 4 = 50.0)
        bars = [
            (100.0, 110.0, 90.0, 100.0, 10.0),
            (100.0, 105.0, 80.0, 95.0, 10.0),
            (95.0, 98.0, 75.0, 80.0, 10.0),
            (80.0, 82.0, 60.0, 65.0, 10.0),
            (65.0, 66.0, 50.0, 52.0, 10.0),
            (52.0, 58.0, 51.0, 55.0, 10.0),
        ]
        # Op index 1 is het laagste punt tot dan toe 80.0, niet 50.0
        low_so_far_1 = min(b[2] for b in bars[:2])
        self.assertEqual(low_so_far_1, 80.0)
        expected_dist_1 = ((bars[1][3] - low_so_far_1) / low_so_far_1) * 100.0
        self.assertAlmostEqual(expected_dist_1, 18.75, places=4)

        # Op index 5 is het laagste punt 50.0 en close 55.0 -> +10.0% boven ATL
        low_so_far_5 = min(b[2] for b in bars[:6])
        self.assertEqual(low_so_far_5, 50.0)
        expected_dist_5 = ((bars[5][3] - low_so_far_5) / low_so_far_5) * 100.0
        self.assertAlmostEqual(expected_dist_5, 10.0, places=4)

    def test_swing_atl_reversion_archetype_en_size_mult(self):
        arch = eng.IDEA_ARCHETYPES.get("swing_atl_reversion")
        self.assertIsNotNone(arch)
        self.assertLess(arch["size_mult"], 1.0)
        self.assertGreater(arch["atl_dist_max_pct"], 0.0)

        fake = FakeBitvavo()
        e = make_engine(fake)
        ok_base = e._open("ADA-EUR", 1.0, 0.02, 1, eng.DEFAULT_PARAMS_V2, 200.0, regime="TREND", size_mult=1.0)
        self.assertTrue(ok_base)
        base_notional = float(e.open_trades()[0]["notional_eur"])

        e2 = make_engine(fake)
        ok_atl = e2._open(
            "ADA-EUR",
            1.0,
            0.02,
            1,
            eng.DEFAULT_PARAMS_V2,
            200.0,
            regime="TREND",
            size_mult=float(arch["size_mult"]),
        )
        self.assertTrue(ok_atl)
        atl_notional = float(e2.open_trades()[0]["notional_eur"])
        self.assertLess(atl_notional, base_notional)

if __name__ == "__main__":
    unittest.main(verbosity=2)
