"""Tests voor de signaalmodules (signal_modules.py + koppeling in app.py).

Draaien:  python -m unittest test_modules -v
Belangrijkste garanties:
  - standaardstrategieën gedragen zich exact als voorheen (zelfde trades),
  - indicatoren kijken nooit vooruit en live (100 candles) geeft dezelfde waarden als de backtest,
  - stemming (OF / EN / puur) werkt zoals bedoeld en wordt door simulator, live en bots gedeeld.
"""
import importlib
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

MODULE = os.getenv("ENGINE_MODULE", "engine")
os.environ["TRADING_MODE"] = "paper"
os.environ["AUTO_EVOLVE_ENABLED"] = "false"
eng = importlib.import_module(MODULE)
sm = eng.sigmod
MARKETS = ["BTC-EUR", "ETH-EUR", "ADA-EUR", "SOL-EUR", "XRP-EUR", "DOT-EUR", "LINK-EUR", "AVAX-EUR"]


def synth(seed, bars=8000, end_ms=1_766_000_000_000, momentum=True):
    r = np.random.default_rng(seed)
    regime = np.repeat(r.choice([0.0005, -0.0002, 0.0, 0.0008], size=bars // 200 + 1), 200)[:bars]
    ret = regime + r.normal(0, 0.004, bars)
    if momentum:
        for i in range(1, bars):
            ret[i] += 0.25 * ret[i - 1]
    close = 100 * np.exp(np.cumsum(ret))
    high = close * (1 + np.abs(r.normal(0, 0.002, bars)))
    low = close * (1 - np.abs(r.normal(0, 0.002, bars)))
    open_ = np.r_[close[0], close[:-1]]
    vol = r.lognormal(3, 0.5, bars)
    ts = end_ms - (bars - np.arange(bars)) * 15 * 60_000
    return pd.DataFrame({"ts": ts.astype("int64"), "open": open_, "high": high, "low": low, "close": close, "volume": vol})


def make_engine():
    e = eng.TradingEngine(db_path=os.path.join(tempfile.mkdtemp(), "t.db"))
    cache = {}

    def history(m, interval, total):
        key = (m, interval)
        if key not in cache:
            base = synth(sum(map(ord, m)))
            if interval == "4h":
                g = base.copy()
                g["grp"] = g["ts"] // (4 * 3600_000)
                cache[key] = g.groupby("grp").agg(ts=("ts", "first"), open=("open", "first"), high=("high", "max"),
                                                  low=("low", "min"), close=("close", "last"),
                                                  volume=("volume", "sum")).reset_index(drop=True)
            else:
                cache[key] = base
        return cache[key].tail(total).reset_index(drop=True)

    e.history = history
    e._top_liquid_eur_markets = lambda limit=25: MARKETS
    e._say = lambda *a, **k: None
    e._hist_cache = cache
    return e


D = eng.DEFAULT_PARAMS_V2


def P(**kw):
    return eng.sanitize_params({**D, **kw})


# neutrale waarden waarbij geen enkele module afgaat
MV0 = (100.0, 101.0, 0.0, 0.0, 99.0, 1e18, 50.0, 0.5)


class TestStemming(unittest.TestCase):
    def call(self, p, mv=MV0, classic=("TREND", False), close=105.0, adx=25.0, rsi=55.0, vr=2.0, bbm=100.0, ema20=100.0,
             up=True, breaker=False):
        return sm.vote_entry(p, classic[0], classic[1], close, adx, rsi, vr, bbm, ema20, mv, up, breaker)

    def test_standaard_is_alleen_klassiek(self):
        self.assertFalse(sm.uses_modules(D))
        self.assertEqual(self.call(D, classic=("RANGE", True)), ("RANGE", True, "klassiek"))
        self.assertEqual(self.call(D, classic=("TREND", False))[1], False)

    def test_breakout(self):
        p = P(w_classic=0, w_brk=1)
        self.assertEqual(self.call(p), ("TREND", True, "brk"))  # close 105 > hh24 100, volume 2.0 >= 1.4, adx 25 >= 18
        self.assertFalse(self.call(p, close=99.0)[1])  # onder de hoogste hoogte
        self.assertFalse(self.call(p, vr=1.0)[1])  # te weinig volume
        self.assertFalse(self.call(p, adx=10.0)[1])
        self.assertFalse(self.call(p, rsi=85.0)[1])  # oververhit
        p72 = P(w_classic=0, w_brk=1, brk_win=1)  # hh72 = 101
        self.assertTrue(self.call(p72)[1])
        self.assertFalse(self.call(p72, close=100.5)[1])

    def test_relatieve_sterkte(self):
        p = P(w_classic=0, w_mom=1)
        mv = (1e18, 1e18, 5.0, 2.0, 99.0, 1e18, 50.0, 0.5)
        self.assertEqual(self.call(p, mv=mv), ("TREND", True, "mom"))
        self.assertFalse(self.call(p, mv=(1e18, 1e18, 5.0, 0.2, 99.0, 1e18, 50.0, 0.5))[1])  # zwakker dan BTC
        self.assertFalse(self.call(p, mv=(1e18, 1e18, 1.0, 2.0, 99.0, 1e18, 50.0, 0.5))[1])  # te weinig stijging
        self.assertFalse(self.call(p, mv=mv, close=99.0, ema20=100.0)[1])  # onder EMA20

    def test_squeeze_release(self):
        p = P(w_classic=0, w_sqz=1)
        mv = (1e18, 1e18, 0.0, 0.0, 1.1, 104.0, 50.0, 0.5)  # was samengeknepen, koers boven bovenband
        self.assertEqual(self.call(p, mv=mv), ("TREND", True, "sqz"))
        self.assertFalse(self.call(p, mv=(1e18, 1e18, 0.0, 0.0, 2.0, 104.0, 50.0, 0.5))[1])  # niet samengeknepen
        self.assertFalse(self.call(p, mv=(1e18, 1e18, 0.0, 0.0, 1.1, 106.0, 50.0, 0.5))[1])  # nog niet boven band

    def test_rsi2_reversie_is_range_familie(self):
        p = P(w_classic=0, w_rev=1)
        mv = (1e18, 1e18, 0.0, 0.0, 99.0, 1e18, 5.0, 0.10)
        self.assertEqual(self.call(p, mv=mv, close=97.0, bbm=100.0), ("RANGE", True, "rev"))
        self.assertFalse(self.call(p, mv=mv, close=100.0, bbm=100.0)[1])  # niet onder het midden
        self.assertFalse(self.call(p, mv=(1e18, 1e18, 0.0, 0.0, 99.0, 1e18, 30.0, 0.10), close=97.0)[1])

    def test_of_en_stemming(self):
        mv_brk = MV0  # alleen breakout gaat af
        p_of = P(w_brk=1)  # klassiek OF brk
        self.assertTrue(self.call(p_of, mv=mv_brk, classic=("TREND", False))[1])
        p_en = P(w_brk=1, vote_min=2)  # klassiek EN brk
        self.assertFalse(self.call(p_en, mv=mv_brk, classic=("TREND", False))[1])
        self.assertEqual(self.call(p_en, mv=mv_brk, classic=("TREND", True)), ("TREND", True, "klassiek+brk"))

    def test_klassiek_uit_negeert_klassiek_signaal(self):
        p = P(w_classic=0, w_brk=1)
        self.assertFalse(self.call(p, mv=(1e18,) * 2 + MV0[2:], classic=("TREND", True))[1])

    def test_geen_instap_bij_breaker_of_zonder_uptrend(self):
        p = P(w_classic=0, w_brk=1)
        self.assertFalse(self.call(p, breaker=True)[1])
        self.assertFalse(self.call(p, up=False)[1])

    def test_genen_herstel_en_opschonen(self):
        self.assertEqual(eng.sanitize_params({**D, "w_classic": 0})["w_classic"], 1)  # minstens 1 stemmer
        self.assertEqual(P(w_brk=1, vote_min=3)["vote_min"], 2)  # niet meer stemmen dan stemmers
        q = sm.canonical(P(w_brk=1, brk_vol=2.5, mom_roc=7.0))  # mom is uit: parameter terug naar standaard
        self.assertEqual(q["mom_roc"], sm.MODULE_DEFAULTS["mom_roc"])
        self.assertEqual(q["brk_vol"], 2.5)

    def test_kleine_verstoring_laat_structuur_intact(self):
        """De validatiepoort verstoort parameters met ±10%: vlaggen mogen daarbij niet omklappen."""
        base = P(w_classic=0, w_brk=1, w_mom=1, vote_min=2, brk_win=1)
        for f in (0.9, 0.95, 1.05, 1.1):
            q = eng.sanitize_params({k: (v * f if isinstance(v, (int, float)) and k != "engine" else v) for k, v in base.items()})
            for k in sm.FLAG_GENES + ("vote_min", "brk_win"):
                self.assertEqual(q[k], base[k], (k, f))

    def test_soortnamen(self):
        self.assertEqual(sm.species(D), "klassiek")
        self.assertEqual(sm.species(P(w_classic=0, w_brk=1)), "brk")
        self.assertEqual(sm.species(P(w_mom=1, vote_min=2)), "klassiek+mom@2")


class TestIndicatoren(unittest.TestCase):
    cols = list(sm.MODULE_COLS)

    def test_geen_vooruitkijken(self):
        df = synth(11)
        full = eng.add_v2_indicators(df)
        for t in (300, 777, 4321):
            cut = eng.add_v2_indicators(df.iloc[: t + 1].copy())
            for c in self.cols:
                a, b = float(full[c].iloc[t]), float(cut[c].iloc[t])
                if np.isnan(a) and np.isnan(b):
                    continue
                self.assertAlmostEqual(a, b, places=9, msg=f"{c} @ {t} verandert als toekomstige data wegvalt")

    def test_live_venster_van_100_candles_gelijk_aan_backtest(self):
        df = synth(12)
        full = eng.add_v2_indicators(df)
        for t in (150, 999, 5000, 7990):
            live = eng.add_v2_indicators(df.iloc[t + 2 - 100: t + 2].copy())  # laatste candle = lopende, iloc[-2] = gesloten
            for c in self.cols:
                a, b = float(full[c].iloc[t]), float(live[c].iloc[-2])
                self.assertAlmostEqual(a, b, places=6, msg=f"{c} @ {t}: live {b} != backtest {a}")

    def test_breakout_hoogte_sluit_eigen_bar_uit(self):
        df = synth(13)
        full = eng.add_v2_indicators(df)
        t = 500
        self.assertAlmostEqual(float(full["hh24"].iloc[t]), float(df["high"].iloc[t - 24:t].max()), places=9)


class TestSimulatie(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = make_engine()
        cls.pm = cls.e._backtest_bundle()["pm"]

    def sim(self, p, **kw):
        return self.e._sim(self.pm, p, None, None, **kw)

    def test_standaard_identiek_aan_oude_simulator(self):
        """Gouden waarden uit de simulator vóór de modules (zelfde seed-data). Slaat over bij andere numpy-reeksen."""
        chk = round(float(synth(sum(map(ord, "ADA-EUR"))).close.sum()), 3)
        if abs(chk - 4059510.994) > 1e-3:
            self.skipTest("andere numpy-versie: testdata wijkt af van de gouden waarden")
        r = self.sim(D)
        self.assertEqual(r["trades"], 1362)
        self.assertAlmostEqual(r["net_pnl_pct"], -4.67, places=2)

    def test_expliciet_klassiek_is_gelijk_aan_standaard(self):
        self.assertEqual(self.sim(D, trades=True), self.sim(P(w_classic=1, w_brk=0, vote_min=1), trades=True))

    def test_modulestrategieen_handelen_en_verschillen(self):
        classic = self.sim(D)
        seen = set()
        for name in ("brk", "mom", "sqz", "rev"):
            r = self.sim(P(w_classic=0, **{f"w_{name}": 1}))
            self.assertGreater(r["trades"], 0, f"{name} deed geen enkele trade")
            seen.add((r["trades"], r["net_pnl_pct"]))
        self.assertEqual(len(seen), 4, "modules gedragen zich identiek")
        self.assertNotEqual((classic["trades"], classic["net_pnl_pct"]), next(iter(seen)))

    def test_en_stemming_is_strenger_dan_of(self):
        of = self.sim(P(w_brk=1))["trades"]
        en = self.sim(P(w_brk=1, vote_min=2))["trades"]
        self.assertLess(en, of)
        self.assertGreater(en, 0)

    def test_zoekzone_respecteert_begin_en_einde(self):
        ts = self.pm["ts"]
        a, b = ts[len(ts) // 4], ts[len(ts) // 2]
        full = self.e._sim(self.pm, P(w_classic=0, w_brk=1), None, None)["trades"]
        part = self.e._sim(self.pm, P(w_classic=0, w_brk=1), a, b)["trades"]
        self.assertLess(part, full)


class TestLiveEnBots(unittest.TestCase):
    def test_live_signaal_geeft_dezelfde_modulewaarden_als_de_backtest(self):
        e = make_engine()
        pm = e._backtest_bundle()["pm"]
        m = "ADA-EUR"
        mi = sorted(MARKETS).index(m)
        base = e.history(m, "15m", 8000)
        btc = e.history("BTC-EUR", "15m", 8000)
        mat = pm["mat"]
        mk = eng._MK
        rows = np.where(mat[:, mk] == mi)[0]
        for pick in (len(rows) - 400, len(rows) - 120, len(rows) // 2):
            row = mat[rows[pick]]
            ts = int(row[0])
            i = int(np.where(base["ts"].to_numpy() == ts)[0][0])
            btc_i = int(np.where(btc["ts"].to_numpy() == ts)[0][0])
            e.candles = lambda mm, n, interval, _i=i: base.iloc[_i + 2 - 100: _i + 2].reset_index(drop=True)
            e._cached_4h_row = lambda mm: {"trend_4h": True, "ema50_4h": 1.0, "ema200_4h": 1.0}
            e._btc_roc48 = float((btc["close"].iloc[btc_i] / btc["close"].iloc[btc_i - 48] - 1.0) * 100.0)
            sig = e._analyze_v2(m, P(w_classic=0, w_brk=1), "", 50.0, 50, None)
            mv = sig["_mv"]
            for j, name in enumerate(sm.MODULE_COLS):
                self.assertAlmostEqual(float(row[20 + j]), float(mv[j]), places=5, msg=f"{name} live != backtest @ {ts}")

    def test_bot_met_modulestrategie_stapt_in_via_stemming(self):
        e = make_engine()
        bot_id = next(iter(eng.TOURNAMENT_BOTS))
        cfg = eng.TOURNAMENT_BOTS[bot_id]
        e._set("tournament_params", json.dumps({bot_id: P(w_classic=0, w_brk=1)}))
        e._bot_params_cache = None
        sig = {"price": 105.0, "rsi": 55.0, "adx": 25.0, "atr": 1.0, "regime": "PAUSE", "vol_ratio": 2.0, "ema20": 100.0,
               "bbm": 100.0, "_bbm": 100.0, "trend_4h": True, "_mv": MV0, "_up": True, "_breaker": False}
        e._update_tournament_locked({"ADA-EUR": sig}, {"coin_risk": [], "coin_boost": {}})
        pos = json.loads(e._get("tournament_positions"))
        self.assertIn("ADA-EUR", pos.get(bot_id, {}))
        self.assertEqual(pos[bot_id]["ADA-EUR"]["regime"], "TREND")
        # andere bots (klassiek, regime PAUSE) stappen niet in
        for other, book in pos.items():
            if other != bot_id:
                self.assertNotIn("ADA-EUR", book)
        self.assertTrue(cfg["name"])

    def test_bot_zonder_modules_gedraagt_zich_als_voorheen(self):
        e = make_engine()
        sig = {"price": 105.0, "rsi": 55.0, "adx": 25.0, "atr": 1.0, "regime": "PAUSE", "vol_ratio": 2.0, "ema20": 100.0,
               "bbm": 100.0, "_bbm": 100.0, "trend_4h": True, "_mv": MV0, "_up": True, "_breaker": False}
        e._update_tournament_locked({"ADA-EUR": sig}, {"coin_risk": [], "coin_boost": {}})
        pos = json.loads(e._get("tournament_positions") or "{}")
        self.assertTrue(all("ADA-EUR" not in book for book in pos.values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
