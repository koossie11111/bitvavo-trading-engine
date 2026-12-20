"""Tests voor het Evolution Lab (evolution.py + koppeling in app.py).

Draaien:  python -m unittest test_evolution -v
De echte backtest wordt vervangen door een synthetisch landschap met een verborgen optimum, zodat we kunnen
controleren dat het proces (a) echt verbetert, (b) de hold-out nooit gebruikt en (c) niet voor ruis valt.
"""
import hashlib
import importlib
import json
import os
import random
import tempfile
import time
import unittest

import numpy as np

MODULE = os.getenv("ENGINE_MODULE", "engine")
os.environ["TRADING_MODE"] = "paper"
os.environ["START_CAPITAL_EUR"] = "200"
os.environ["AUTO_EVOLVE_ENABLED"] = "false"
eng = importlib.import_module(MODULE)
DAY = 86400_000

OPT = {**eng.DEFAULT_PARAMS_V2, "adx_trend": 29.0, "rsi_trend_min": 44.0, "rsi_trend_max": 63.0, "vol_mult_trend": 1.5,
       "rsi_range_max": 30.0, "vol_mult_range": 1.3, "atr_stop": 3.3, "atr_trail": 3.1, "be_trigger_pct": 2.0,
       "rsi_exit": 83.0, "max_hold_bars": 100, "adx_range": 17.0, "be_lock_pct": 1.0}


def _seeded(p, extra=""):
    key = json.dumps({k: round(float(v), 2) for k, v in sorted(p.items()) if k != "engine"}) + extra
    return random.Random(int(hashlib.md5(key.encode()).hexdigest()[:8], 16))


def make_landscape(engine, flat=False, log=None, reward=None):
    def sim(pm, p, a=None, b=None, mult=1.0, trades=False):
        if log is not None:
            log.append((a, b))
        days = max(0.01, (b - a) / DAY)
        d = engine._param_distance(p, OPT)
        noise = _seeded(p, f"{int(a)}").gauss(0, 1.2)
        base = 0.0 if flat else (0.30 - 1.5 * d)  # % per dag
        if reward and not flat:
            base += reward(p)
        net = base * days + noise * (days / 30.0) ** 0.5 - (mult - 1.0) * 0.25 * days / 10.0
        res = {"trades": 40, "win_rate": 55.0, "max_dd_pct": -1.0 - 15.0 * d - abs(noise) * 0.3,
               "profit_factor": 1.5, "net_pnl_eur": net * 2.0, "net_pnl_pct": net}
        if trades:
            r = _seeded(p, "pnl")
            mean = 0.0 if flat else max(-0.3, 1.2 - 6.0 * d + (reward(p) * 8.0 if reward else 0.0))
            res["trade_pnls"] = [r.gauss(mean, 1.2) for _ in range(40)]
        return res
    return sim


def make_engine(days=80, flat=False, log=None, reward=None):
    tmp = tempfile.mkdtemp()
    e = eng.TradingEngine(db_path=os.path.join(tmp, "t.db"))
    t0 = 1_700_000_000_000
    ts = np.arange(t0, t0 + days * DAY, 15 * 60_000, dtype="float64")
    pm = {"ts": ts, "mat": np.zeros((len(ts), 2)), "markets": ["ADA-EUR"]}
    e._backtest_bundle = lambda bars=None: {"pm": pm, "ts": time.time(), "bars": len(ts), "markets": ["ADA-EUR"]}
    e._sim = make_landscape(e, flat=flat, log=log, reward=reward)
    e._say = lambda *a, **k: None
    return e


def evolver(e, **over):
    ev = e.evolver
    ev.pop_size, ev.generations, ev.time_budget = 16, 5, 120.0
    for k, v in over.items():
        setattr(ev, k, v)
    return ev


class TestEvolutie(unittest.TestCase):
    def test_vindt_betere_strategie_en_promoveert_via_poort(self):
        e = make_engine()
        gate_calls = []

        def fake_gate(params, bundle=None, fail_fast=False):
            gate_calls.append(params)
            return {"passed": True, "reasons": ["ok"], "holdout": {"net_pnl_pct": 3.0, "trades": 12}}
        e.validate_candidate = fake_gate
        rep = e.run_evolution(seed=7)
        self.assertTrue(rep["ok"])
        self.assertTrue(rep["improvement"], rep["reasons"])
        self.assertGreater(rep["champion"]["fitness"], rep["incumbent"]["fitness"] + 0.3)
        self.assertEqual(len(gate_calls), 1, "maximaal 1 hold-out-look per run")
        self.assertIsNotNone(rep["promoted_version"])
        with e._conn() as c:
            row = c.execute("SELECT status, source FROM strategies WHERE version=?", (rep["promoted_version"],)).fetchone()
        self.assertEqual((row["status"], row["source"]), ("candidate", "evolution"))
        # nieuwe strategie ligt dichter bij het verborgen optimum dan de actieve
        _, active = e.active_strategy()
        self.assertLess(e._param_distance(gate_calls[0], OPT), e._param_distance(active, OPT))

    def test_zoektocht_gebruikt_hold_out_nooit(self):
        log = []
        e = make_engine(log=log)
        e.validate_candidate = lambda *a, **k: {"passed": False, "reasons": ["test"]}
        e.run_evolution(seed=3)
        z = e._zones(e._backtest_bundle()["pm"])
        self.assertGreater(len(log), 50)
        self.assertTrue(all(b <= z["hs"] + 1e-6 for _, b in log), "een simulatie reikte tot in de hold-out")

    def test_budget_op_geen_validatie_en_geen_look(self):
        e = make_engine()
        e._zones(e._backtest_bundle()["pm"])  # eerst de hold-out verankeren
        e._set("holdout_looked_params", json.dumps(["a", "b", "c"]))
        e._set("holdout_looks", "3")
        called = []
        e.validate_candidate = lambda *a, **k: called.append(1) or {"passed": True}
        rep = e.run_evolution(seed=7)
        self.assertEqual(called, [])
        self.assertIsNone(rep["promoted_version"])
        self.assertTrue(any("budget" in r for r in rep["reasons"]), rep["reasons"])

    def test_ruis_levert_zelden_vals_alarm(self):
        positives = 0
        for seed in range(8):
            e = make_engine(flat=True)
            e.validate_candidate = lambda *a, **k: {"passed": True, "reasons": [], "holdout": {}}
            rep = e.run_evolution(seed=seed, generations=4, population=14)
            positives += 1 if rep["improvement"] else 0
        self.assertLessEqual(positives, 1, f"{positives}/8 valse verbeteringen op pure ruis")

    def test_actieve_strategie_blijft_onaangeroerd(self):
        e = make_engine()
        e.validate_candidate = lambda *a, **k: {"passed": True, "reasons": [], "holdout": {}}
        v0, p0 = e.active_strategy()
        e.run_evolution(seed=5)
        v1, p1 = e.active_strategy()
        self.assertEqual((v0, p0), (v1, p1), "Evolution Lab mag nooit zelf activeren")

    def test_tijdbudget_wordt_gerespecteerd(self):
        e = make_engine()
        e.validate_candidate = lambda *a, **k: {"passed": False, "reasons": []}
        t = time.time()
        rep = e.run_evolution(seed=1, time_budget=10.0, generations=30, population=40)
        self.assertLess(time.time() - t, 25.0)
        self.assertTrue(rep["ok"])

    def test_tweede_run_tegelijk_wordt_geweigerd(self):
        e = make_engine()
        e._evolve_running = True
        self.assertFalse(e.run_evolution()["ok"])


class TestZaden(unittest.TestCase):
    def test_bestaande_strategieen_zijn_zaden(self):
        e = make_engine()
        cand = {**eng.DEFAULT_PARAMS_V2, "atr_stop": 3.9, "adx_trend": 33.0}
        v = e._insert_strategy(cand, "candidate", "test", 1.0, {}, "x", "T")
        seeds, active = e.evolver.gather_seeds()
        origins = [o for _, o in seeds]
        self.assertIn("actief", origins)
        self.assertTrue(any(o == f"db:v{v}" for o in origins), origins)
        self.assertTrue(any(o.startswith("archetype:") for o in origins))
        self.assertTrue(any(o.startswith("bot:") for o in origins))

    def test_zaden_zijn_uniek_en_geldig(self):
        e = make_engine()
        seeds, _ = e.evolver.gather_seeds()
        for i, (p, _) in enumerate(seeds):
            for k, (lo, hi, _t) in eng.PARAM_BOUNDS_V2.items():
                self.assertTrue(lo <= p[k] <= hi, (k, p[k]))
            for q, _ in seeds[i + 1:]:
                self.assertGreaterEqual(e.evolver._dist(p, q), 0.02)


class TestBots(unittest.TestCase):
    def _forward(self, e, trades=15, pnl=None):
        bots = json.loads(e._get("tournament_bots", "{}") or "{}")
        for i, b in enumerate(bots):
            bots[b]["closed_trades"] = trades
            bots[b]["realized_pnl"] = (pnl or {}).get(b, 1.0)
        e._set("tournament_bots", json.dumps(bots))
        return list(bots)

    def test_standaard_parameters_zonder_override(self):
        e = make_engine()
        bid, cfg = next(iter(eng.TOURNAMENT_BOTS.items()))
        self.assertEqual(e._bot_params(bid, cfg), cfg["params"])

    def test_zwakste_bot_wordt_vervangen_door_betere_afwijkende_strategie(self):
        e = make_engine()
        e.validate_candidate = lambda *a, **k: {"passed": False, "reasons": []}
        ids = self._forward(e, pnl={b: (5.0 if b != "range_sniper" else -8.0) for b in eng.TOURNAMENT_BOTS})
        before = {b: e._bot_params(b, eng.TOURNAMENT_BOTS[b]) for b in ids}
        rep = e.run_evolution(seed=11)
        info = rep["bots"]
        self.assertTrue(info["forward_used"])
        changed = [b for b in ids if e._bot_params(b, eng.TOURNAMENT_BOTS[b]) != before[b]]
        self.assertTrue(changed, "minstens één bot moet verbeterd of vervangen zijn")
        after = {b: e._bot_params(b, eng.TOURNAMENT_BOTS[b]) for b in ids}
        for b in changed:  # nieuwe bot lijkt niet op een andere bot (diversiteit)
            for o in ids:
                if o != b:
                    self.assertGreaterEqual(e.evolver._dist(after[b], after[o]), 0.02)
        for b in changed:  # verbetering volgens fitness op zoekdata
            self.assertLess(e._param_distance(after[b], OPT), e._param_distance(before[b], OPT) + 0.05)
        st = json.loads(e._get("evo_state"))
        self.assertTrue(st["bot_lineage"])

    def test_cooldown_voorkomt_direct_opnieuw_vervangen(self):
        e = make_engine()
        e.validate_candidate = lambda *a, **k: {"passed": False, "reasons": []}
        self._forward(e, pnl={b: (5.0 if b != "range_sniper" else -8.0) for b in eng.TOURNAMENT_BOTS})
        rep1 = e.run_evolution(seed=11)
        snap = json.loads(e._get("tournament_params"))
        rep2 = e.run_evolution(seed=12)
        self.assertIsNone(rep2["bots"]["replaced"], "max 1 vervanging per cooldown-periode")
        # bots die net veranderd zijn, blijven binnen de cooldown ongemoeid
        touched = set(snap) & ({rep1["bots"]["replaced"]["bot"]} if rep1["bots"]["replaced"] else set())
        now = json.loads(e._get("tournament_params"))
        for b in touched:
            self.assertEqual(now[b], snap[b])

    def test_bots_gebruiken_geevolueerde_parameters_in_toernooi(self):
        e = make_engine()
        bid, cfg = next(iter(eng.TOURNAMENT_BOTS.items()))
        new = {**cfg["params"], "atr_stop": 4.1}
        e._set("tournament_params", json.dumps({bid: new}))
        e._bot_params_cache = None
        self.assertEqual(e._bot_params(bid, cfg)["atr_stop"], 4.1)

    def test_state_en_status_bevatten_evolution(self):
        e = make_engine()
        e.validate_candidate = lambda *a, **k: {"passed": False, "reasons": []}
        e.run_evolution(seed=2)
        st = e.get_evolution_state()
        self.assertEqual(st["runs"], 1)
        self.assertGreater(st["trials_total"], 10)
        self.assertGreater(st["hof_size"], 0)
        self.assertFalse(st["running"])


class TestModuleEvolutie(unittest.TestCase):
    """Nieuwe strategiesoorten (signaalmodules) ontdekken en behouden."""

    @staticmethod
    def reward_brk_puur(p):
        return 0.30 if (p["w_brk"] and not p["w_classic"] and not p["w_mom"]) else 0.0

    @staticmethod
    def reward_brk_mom_of(p):  # gradient: mom 0.2, brk 0.1, samen 0.3 (brk+mom zit niet in de zaden)
        if p["w_classic"]:
            return 0.0
        return 0.10 * p["w_brk"] + 0.20 * p["w_mom"]

    def _run(self, reward, seed=3, **kw):
        e = make_engine(reward=reward)
        e.validate_candidate = lambda *a, **k: {"passed": True, "reasons": [], "holdout": {"net_pnl_pct": 2.0, "trades": 10}}
        return e, e.run_evolution(seed=seed, **kw)

    def test_modulesoorten_staan_in_de_startpopulatie(self):
        e = make_engine()
        seeds, active = e.evolver.gather_seeds()
        origins = {o for _, o in seeds}
        for name in eng.sigmod.MODULES:
            for mode in ("of", "puur", "en"):
                self.assertIn(f"module:{name}:{mode}", origins)

    def test_vindt_en_promoveert_nieuwe_soort(self):
        e, rep = self._run(self.reward_brk_puur)
        self.assertTrue(rep["improvement"], rep["reasons"])
        self.assertEqual(rep["champion"]["species"], "brk")
        self.assertIsNotNone(rep["promoted_version"])
        with e._conn() as c:
            row = c.execute("SELECT params FROM strategies WHERE version=?", (rep["promoted_version"],)).fetchone()
        p = json.loads(row["params"])
        self.assertEqual((p["w_brk"], p["w_classic"]), (1, 0))

    def test_ontdekt_combinatie_die_niet_in_de_zaden_zit_via_structuurmutatie(self):
        found = 0
        for seed in (1, 2, 3):
            e, rep = self._run(self.reward_brk_mom_of, seed=seed, generations=8, population=24)
            top = rep["species"][0]["soort"] if rep["species"] else ""
            found += 1 if top == "brk+mom" else 0
        self.assertGreaterEqual(found, 2, f"combinatie slechts in {found}/3 runs gevonden")

    def test_operatorkennis_wordt_bewaard_en_hergebruikt(self):
        e, rep = self._run(self.reward_brk_mom_of, seed=5)
        st = json.loads(e._get("evo_state"))
        self.assertTrue(set(eng_ops()) <= set(st["ops"]))
        self.assertTrue(all(st["ops"][o][0] > 0 for o in eng_ops()))
        before = {k: list(v) for k, v in st["ops"].items()}
        e.run_evolution(seed=6)
        # tweede run startte met de bewaarde statistieken (vervallen + aangevuld, dus niet op nul)
        self.assertTrue(e.evolver.op_stats["structuur"][0] > before["structuur"][0] * 0.5)
        probs = e.evolver._op_probs()
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertTrue(all(p >= 0.06 for p in probs.values()))

    def test_soorten_blijven_naast_elkaar_bestaan(self):
        e, rep = self._run(self.reward_brk_puur, seed=4)
        self.assertGreaterEqual(len(rep["species"]), 3, rep["species"])
        self.assertGreaterEqual(rep["generations"][-1]["soorten"], 3)

    def test_dormante_genen_maken_geen_schijnvarianten(self):
        e = make_engine()
        _, base = e.active_strategy()
        a = e.evolver._san({**base, "mom_roc": 7.0, "rev_ibs": 0.3})  # modules staan uit
        b = e.evolver._san({**base, "mom_roc": 2.0, "rev_ibs": 0.1})
        self.assertEqual(a, b)
        self.assertEqual(e.evolver._hash(a), e.evolver._hash(b))

    def test_structuurmutatie_geeft_altijd_geldige_andere_soorten(self):
        e = make_engine()
        ev = e.evolver
        ev.rng.seed(1)
        _, base = e.active_strategy()
        changed = 0
        for _ in range(200):
            q = ev._structural(base)
            self.assertEqual(q, ev._san(q))  # al geldig en opgeschoond
            self.assertGreaterEqual(len(eng.sigmod.enabled_voters(q)), 1)
            self.assertLessEqual(q["vote_min"], len(eng.sigmod.enabled_voters(q)))
            changed += 1 if ev._species(q) != ev._species(base) else 0
        self.assertGreater(changed, 100)

    def test_immigranten_zijn_geldig_en_gevarieerd(self):
        e = make_engine()
        ev = e.evolver
        ev.rng.seed(2)
        _, base = e.active_strategy()
        kinds = set()
        for _ in range(60):
            q = ev._random_individual(base)
            self.assertEqual(q, ev._san(q))
            kinds.add(ev._species(q))
        self.assertGreaterEqual(len(kinds), 4)

    def test_bots_krijgen_een_nieuwe_soort(self):
        e = make_engine(reward=self.reward_brk_puur)
        e.validate_candidate = lambda *a, **k: {"passed": False, "reasons": []}
        bots = json.loads(e._get("tournament_bots", "{}") or "{}")
        for i, b in enumerate(bots):
            bots[b]["closed_trades"] = 15
            bots[b]["realized_pnl"] = -8.0 if i == 0 else 5.0
        e._set("tournament_bots", json.dumps(bots))
        rep = e.run_evolution(seed=9)
        info = rep["bots"]
        self.assertTrue(info["replaced"], info)
        self.assertEqual(info["replaced"]["soort"], "brk")
        self.assertIn("brk", info["soorten"].values())

    def test_hold_out_blijft_veilig_met_modules(self):
        log = []
        e = make_engine(log=log, reward=self.reward_brk_puur)
        e.validate_candidate = lambda *a, **k: {"passed": False, "reasons": []}
        e.run_evolution(seed=3)
        z = e._zones(e._backtest_bundle()["pm"])
        self.assertTrue(all(b <= z["hs"] + 1e-6 for _, b in log))


def eng_ops():
    return importlib.import_module("evolution").OPS


if __name__ == "__main__":
    unittest.main(verbosity=2)
