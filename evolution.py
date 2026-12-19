"""Zelfverbeterend strategieproces voor de trading-engine (Evolution Lab, versie 2).

Wat dit doet
------------
1. Gebruikt BESTAANDE strategieën als startpunt: actieve strategie, kandidaten uit de database, de 5 toernooi-bots,
   de Idea Factory-archetypes en de hall-of-fame van eerdere runs.
2. Bouwt NIEUWE strategiesoorten uit de signaalmodules (breakout, relatieve sterkte, squeeze-release, RSI2-reversie,
   en stemcombinaties daarvan). Zie signal_modules.py. Een strategie is dus een combinatie van "welke stemmers staan
   aan" + "hoeveel moeten het eens zijn" + de drempels van elke stemmer.
3. Verbetert alles met een evolutionair proces dat:
   - strategiesoorten naast elkaar in leven houdt (soortelitisme en overbevolkingsstraf), zodat een nieuw type
     niet direct door de klassieke strategie wordt weggedrukt;
   - LEERT welke zoekoperatoren werken (mutatie, kruising, structuurwijziging, module-fijnslijpen) en daar vaker
     voor kiest; die kennis blijft tussen runs bewaard;
   - dormante genen opruimt (parameters van uitgeschakelde modules) zodat er geen schijn-varianten worden getest.
4. Beoordeelt uitsluitend op de ZOEK-data [t0, hold-out). De hold-out wordt nooit in de zoektocht gebruikt; alleen de
   allerbeste kandidaat gaat (maximaal 1x per run) door de validatiepoort van de engine.
5. Laat de 5 toernooi-bots meeverbeteren en zorgt dat ze verschillende strategiesoorten gaan vertegenwoordigen.

Beperking (eerlijk): nieuwe soorten zijn combinaties van de ingebouwde modules; volledig nieuwe signaalideeën
vragen een nieuwe module in signal_modules.py (één kleine, geteste functie).
"""
import json
import math
import os
import random
import time
from collections import Counter

EVO_VERSION = 2
OPS = ("mutatie", "kruising", "structuur", "module")  # operatoren die het bandit-leren kiest (immigranten apart)


def _f(x, d=0.0):
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return d
        return v
    except (TypeError, ValueError):
        return d


class _Ctx:
    """Zoekcontext: data, zoekzone (zonder hold-out), tijdbudget en cache."""

    def __init__(self, pm, z, blocks, deadline):
        self.pm = pm
        self.t0 = float(z["t0"])
        self.hs = float(z["hs"])
        self.blocks = []
        span = max(1.0, self.hs - self.t0)
        for i in range(blocks):
            self.blocks.append((self.t0 + i * span / blocks, self.t0 + (i + 1) * span / blocks))
        self.days_total = max(0.01, span / 86400_000.0)
        self.deadline = deadline
        self.cache = {}
        self.evals = 0
        self.sim_calls = 0

    def expired(self):
        return time.time() >= self.deadline


class StrategyEvolver:
    def __init__(self, engine, mod, seed=None):
        self.e = engine
        self.m = mod
        self.sm = mod.sigmod
        self.rng = random.Random(seed)
        g = os.getenv
        self.pop_size = max(8, min(80, int(g("EVO_POPULATION", "28"))))
        self.generations = max(1, min(30, int(g("EVO_GENERATIONS", "8"))))
        self.n_blocks = max(3, min(10, int(g("EVO_BLOCKS", "6"))))
        self.time_budget = max(10.0, float(g("EVO_TIME_BUDGET_SEC", "240")))
        self.elite = max(1, int(g("EVO_ELITE", "2")))
        self.species_keep = max(0, int(g("EVO_SPECIES_KEEP", "4")))
        self.crowding = max(0.0, float(g("EVO_CROWDING", "0.35")))
        self.niche_prob = min(0.9, max(0.0, float(g("EVO_NICHE_PROB", "0.35"))))
        self.immigrant_pct = min(0.4, max(0.0, float(g("EVO_IMMIGRANT_PCT", "0.12"))))
        self.min_trades = max(5, int(g("EVO_MIN_TRADES", "20")))
        self.min_improve = max(0.0, float(g("EVO_MIN_IMPROVE", "0.30")))
        self.deflate = max(0.0, float(g("EVO_DEFLATE", "1.0")))
        self.stage2_frac = min(1.0, max(0.2, float(g("EVO_STAGE2_FRAC", "0.6"))))
        self.min_dist = 0.02
        self.bot_min_dist = 0.06
        self.bot_min_forward = max(1, int(g("EVO_BOT_MIN_FORWARD_TRADES", "10")))
        self.bot_cooldown_sec = max(0.0, float(g("EVO_BOT_COOLDOWN_HOURS", "24"))) * 3600.0
        self.max_validations = max(0, int(g("EVO_MAX_VALIDATIONS", "1")))
        self.hof_size = 12
        self.op_stats = {}  # operator -> [pogingen, successen] (vervallend), bewaard tussen runs

    # ------------------------------------------------------------------ helpers
    def _bounds(self):
        return self.m.PARAM_BOUNDS_V2

    def _san(self, p):
        """Geldig maken én opruimen: parameters van uitgeschakelde modules gaan terug naar de standaard."""
        return self.sm.canonical(self.m.sanitize_params({**p, "engine": self.m.V2_ENGINE}))

    def _species(self, p):
        return self.sm.species(p)

    def _dist(self, a, b):
        """Afstand tussen strategieën: klassieke genen + structuur (welke modules) + parameters van actieve modules."""
        sm, B = self.sm, self._bounds()

        def nd(k):
            lo, hi, _ = B[k]
            return abs(float(a[k]) - float(b[k])) / max(1e-9, hi - lo)

        base_keys = [k for k in B if k not in sm.MODULE_BOUNDS]
        base = sum(nd(k) for k in base_keys) / len(base_keys)
        struct_keys = list(sm.FLAG_GENES) + ["vote_min"]
        struct = sum(nd(k) for k in struct_keys) / len(struct_keys)
        mod_keys = []
        for name in sm.MODULES:
            if sm.on(a, f"w_{name}") or sm.on(b, f"w_{name}"):
                mod_keys += list(sm.MODULE_PARAMS[name])
        mod = sum(nd(k) for k in mod_keys) / len(mod_keys) if mod_keys else 0.0
        return base + 0.5 * struct + 0.5 * mod

    def _hash(self, p):
        q = {k: (round(float(v), 3) if isinstance(v, (int, float)) else v) for k, v in sorted(p.items())}
        return json.dumps(q, sort_keys=True)

    def _state(self):
        try:
            raw = self.e._get("evo_state", "{}") or "{}"
            st = json.loads(raw)
            return st if isinstance(st, dict) else {}
        except Exception as ex:
            self.m.log_swallowed("evo.state_read", ex)
            return {}

    def _save_state(self, st):
        self.e._set("evo_state", json.dumps(st))

    # ------------------------------------------------------------------ evaluatie
    def _sim(self, ctx, p, a, b, mult=1.0, trades=False):
        ctx.sim_calls += 1
        # Veiligheidsrail: de zoektocht mag nooit in de hold-out kijken.
        if b is None or b > ctx.hs + 1e-6:
            raise RuntimeError("zoektocht probeerde de hold-out te gebruiken")
        r = self.e._sim(ctx.pm, p, a, b, mult=mult, trades=trades)
        return r if isinstance(r, dict) else {}

    def _stage1(self, ctx, p):
        r = self._sim(ctx, p, ctx.t0, ctx.hs, trades=True)
        pnls = r.pop("trade_pnls", []) or []
        n = _f(r.get("trades"))
        net = _f(r.get("net_pnl_pct"))
        dd = _f(r.get("max_dd_pct"))
        monthly = net * 30.0 / ctx.days_total
        cvar = self.m.compute_cvar(pnls, alpha=0.05) if pnls else 0.0
        cap = max(1.0, float(self.e.start_capital or 1.0))
        cvar_pen = min(0.0, _f(cvar) / cap * 100.0) * 1.5
        proxy = monthly + 0.5 * dd + cvar_pen - (3.0 if n < self.min_trades else 0.0)
        t = 0.0
        if len(pnls) >= 5:
            mu = sum(pnls) / len(pnls)
            var = sum((x - mu) ** 2 for x in pnls) / max(1, len(pnls) - 1)
            sd = math.sqrt(var)
            t = mu / (sd / math.sqrt(len(pnls))) if sd > 1e-12 else 0.0
        return {"proxy": proxy, "monthly": monthly, "dd": dd, "trades": n, "t_stat": t, "cvar_pen": cvar_pen}

    def _stage2(self, ctx, p, s1):
        rets, dds = [], []
        for (a, b) in ctx.blocks:
            r = self._sim(ctx, p, a, b)
            days = max(0.01, (b - a) / 86400_000.0)
            rets.append(_f(r.get("net_pnl_pct")) * 30.0 / days)
            dds.append(_f(r.get("max_dd_pct")))
        stress = self._sim(ctx, p, ctx.t0, ctx.hs, mult=2.0)
        stress_m = _f(stress.get("net_pnl_pct")) * 30.0 / ctx.days_total
        k = len(rets)
        mean = sum(rets) / k
        std = math.sqrt(sum((x - mean) ** 2 for x in rets) / max(1, k - 1))
        dd_ref = min(dds + [s1["dd"]])
        pos = sum(1 for x in rets if x > 0)
        fitness = (
            mean - 0.75 * std + 0.4 * dd_ref + 0.3 * stress_m + s1["cvar_pen"]
            - (3.0 if s1["trades"] < self.min_trades else 0.0)
        )
        return {"fitness": fitness, "mean_m": mean, "std_m": std, "pos_blocks": pos, "blocks": rets,
                "stress_m": stress_m, "dd": dd_ref}

    def _evaluate(self, ctx, p, origin="", full=False):
        """Eén kandidaat evalueren (cache). full=True dwingt fase 2 af."""
        p = self._san(p)
        h = self._hash(p)
        hit = ctx.cache.get(h)
        if hit is not None and (hit["stage"] == 2 or not full):
            return hit
        if hit is None:
            s1 = self._stage1(ctx, p)
            hit = {"params": p, "hash": h, "origin": origin, "stage": 1, "proxy": s1["proxy"],
                   "fitness": s1["proxy"] - 2.0, "trades": s1["trades"], "t_stat": s1["t_stat"],
                   "dd": s1["dd"], "cvar_pen": s1["cvar_pen"], "pos_blocks": 0, "blocks": [], "stress_m": 0.0,
                   "mean_m": s1["monthly"], "std_m": 0.0}
            ctx.cache[h] = hit
            ctx.evals += 1
        if full and hit["stage"] == 1:
            self._promote_stage2(ctx, hit)
        return hit

    def _promote_stage2(self, ctx, r):
        s2 = self._stage2(ctx, r["params"], {"dd": r["dd"], "cvar_pen": r["cvar_pen"], "trades": r["trades"]})
        r.update(s2)
        r["stage"] = 2
        n = max(2, len(ctx.cache))
        r["deflated_t"] = r["t_stat"] - self.deflate * math.sqrt(2.0 * math.log(n))

    def _evaluate_many(self, ctx, items):
        """Gestaffeld: alle kandidaten fase 1, de beste fractie ook fase 2. Geeft een lijst gelijk aan items
        (None voor kandidaten die door het tijdbudget niet meer aan bod kwamen)."""
        out = []
        for p, origin in items:
            if ctx.expired():
                out.append(None)
                continue
            out.append(self._evaluate(ctx, p, origin))
        done = [r for r in out if r is not None]
        if not done:
            return out
        ranked = sorted(done, key=lambda r: r["proxy"], reverse=True)
        keep = max(2, int(math.ceil(len(ranked) * self.stage2_frac)))
        for r in ranked[:keep]:
            if ctx.expired():
                break
            if r["stage"] == 1:
                self._promote_stage2(ctx, r)
        return out

    # ------------------------------------------------------------------ zaden (bestaande strategieën + modulesoorten)
    def module_seeds(self, active):
        """Elke module als: 'of' (klassiek OF module), 'puur' (alleen de module), 'en' (klassiek EN module)."""
        out = []
        for name in self.sm.MODULES:
            out.append(({**active, f"w_{name}": 1}, f"module:{name}:of"))
            out.append(({**active, "w_classic": 0, f"w_{name}": 1}, f"module:{name}:puur"))
            out.append(({**active, f"w_{name}": 1, "vote_min": 2}, f"module:{name}:en"))
        return out

    def gather_seeds(self):
        m, e = self.m, self.e
        seeds = []  # (params, origin)
        try:
            _, active = e.active_strategy()
            seeds.append((active, "actief"))
        except Exception as ex:
            m.log_swallowed("evo.seed_active", ex)
            active = dict(m.DEFAULT_PARAMS_V2)
        try:
            with e._conn() as c:
                rows = c.execute(
                    "SELECT version, params FROM strategies WHERE status IN ('active','candidate','retired','rejected') "
                    "ORDER BY COALESCE(score,-999) DESC, version DESC LIMIT 30"
                ).fetchall()
            for r in rows:
                try:
                    p = m.sanitize_params(json.loads(r["params"]))
                    if m.is_v2(p):
                        seeds.append((p, f"db:v{r['version']}"))
                except Exception as ex:
                    m.log_swallowed("evo.seed_db_row", ex)
        except Exception as ex:
            m.log_swallowed("evo.seed_db", ex)
        for bot_id, cfg in m.TOURNAMENT_BOTS.items():
            try:
                seeds.append((e._bot_params(bot_id, cfg), f"bot:{bot_id}"))
            except Exception as ex:
                m.log_swallowed("evo.seed_bot", ex)
        for p in self._state().get("hof", []):
            try:
                seeds.append((self._san(p["params"]), "hof"))
            except Exception as ex:
                m.log_swallowed("evo.seed_hof", ex)
        for name, arch in m.IDEA_ARCHETYPES.items():
            try:
                seeds.append((self._san({**active, **arch.get("overrides", {})}), f"archetype:{name}"))
            except Exception as ex:
                m.log_swallowed("evo.seed_arch", ex)
        seeds.append((dict(m.DEFAULT_PARAMS_V2), "standaard"))
        active = self._san(active)
        seeds += self.module_seeds(active)
        uniq = []
        for p, o in seeds:
            p = self._san(p)
            if all(self._dist(p, q) >= self.min_dist for q, _ in uniq):
                uniq.append((p, o))
        return uniq, active

    # ------------------------------------------------------------------ operatoren
    def _active_keys(self, p):
        """Genen die voor deze strategie iets doen: klassieke genen + parameters van ingeschakelde modules."""
        keys = [k for k in self._bounds() if k not in self.sm.MODULE_BOUNDS]
        for name in self.sm.MODULES:
            if self.sm.on(p, f"w_{name}"):
                keys += list(self.sm.MODULE_PARAMS[name])
        return keys

    def _clip(self, k, v):
        lo, hi, typ = self._bounds()[k]
        v = min(hi, max(lo, v))
        return int(round(v)) if typ is int else round(v, 2)

    def _random_individual(self, base):
        """Immigrant: willekeurige drempels én een willekeurige (kleine) soort."""
        sm = self.sm
        c = dict(base)
        for k in self._bounds():
            lo, hi, typ = self._bounds()[k]
            if k in sm.FLAG_GENES or k == "vote_min":
                continue
            c[k] = self._clip(k, self.rng.uniform(lo, hi))
        pool = ["klassiek"] + list(sm.MODULES)
        chosen = self.rng.sample(pool, self.rng.choice([1, 1, 2]))
        for k in sm.FLAG_GENES:
            c[k] = 0
        for name in chosen:
            c["w_classic" if name == "klassiek" else f"w_{name}"] = 1
        c["vote_min"] = self.rng.randint(1, len(chosen))
        return self._san(c)

    def _mutate(self, p, scale, prob, keys=None):
        c = dict(p)
        keys = keys if keys is not None else self._active_keys(p)
        changed = False
        for k in keys:
            lo, hi, _ = self._bounds()[k]
            if self.rng.random() < prob:
                c[k] = self._clip(k, self.rng.gauss(float(c[k]), (hi - lo) * scale))
                changed = True
        if not changed and keys:
            k = self.rng.choice(keys)
            lo, hi, _ = self._bounds()[k]
            c[k] = self._clip(k, self.rng.gauss(float(c[k]), (hi - lo) * scale))
        return self._san(c)

    def _crossover(self, a, b, alpha=0.3):
        c = dict(a)
        for k, (lo, hi, typ) in self._bounds().items():
            if k in self.sm.FLAG_GENES or k == "vote_min":
                c[k] = a[k] if self.rng.random() < 0.5 else b[k]
                continue
            x, y = float(a[k]), float(b[k])
            l, h = min(x, y), max(x, y)
            d = h - l
            c[k] = self._clip(k, self.rng.uniform(l - alpha * d, h + alpha * d))
        return self._san(c)

    def _structural(self, p):
        """Verandert de SOORT: module aan/uit, klassiek aan/uit of het aantal benodigde stemmen."""
        sm, B = self.sm, self._bounds()
        q = dict(p)
        kind = self.rng.choice([("toggle", n) for n in sm.MODULES] + [("classic", None), ("vote", None)])
        if kind[0] == "toggle":
            key = f"w_{kind[1]}"
            if sm.on(q, key):
                q[key] = 0
            else:
                q[key] = 1
                for k in sm.MODULE_PARAMS[kind[1]]:  # nieuwe module: start rond de standaard, met ruis
                    lo, hi, _ = B[k]
                    q[k] = self._clip(k, sm.MODULE_DEFAULTS[k] + self.rng.gauss(0.0, (hi - lo) * 0.15))
        elif kind[0] == "classic":
            q["w_classic"] = 0 if sm.on(q, "w_classic") else 1
        else:
            n = max(1, len(sm.enabled_voters(q)))
            q["vote_min"] = self.rng.randint(1, n)
        return self._san(q)

    def _module_jitter(self, p, scale):
        """Slijpt alleen de drempels van de ingeschakelde modules (grotere stap)."""
        keys = []
        for name in self.sm.MODULES:
            if self.sm.on(p, f"w_{name}"):
                keys += list(self.sm.MODULE_PARAMS[name])
        if not keys:
            return self._mutate(p, scale, 0.3)
        return self._mutate(p, min(0.25, scale * 2.5), 0.5, keys=keys)

    def _select(self, ranked, counts, k=3):
        """Toernooiselectie met overbevolkingsstraf: drukke soorten worden minder vaak gekozen."""
        if len(counts) > 1 and self.rng.random() < self.niche_prob:
            # niche-selectie: kies een willekeurige soort en neem de beste van twee leden, zodat ook zwakkere
            # soorten hun eigen optimum blijven verbeteren (portfolio van soorten in plaats van één winnaar)
            sp = self.rng.choice(sorted(counts))
            members = [r for r in ranked if self._species(r["params"]) == sp]
            if members:
                return max(self.rng.sample(members, min(2, len(members))), key=lambda r: r["fitness"])
        pool = self.rng.sample(ranked, min(k, len(ranked)))
        return max(pool, key=lambda r: r["fitness"] - self.crowding * math.log(max(1, counts.get(self._species(r["params"]), 1))))

    def _distinct(self, p, others):
        return all(self._dist(p, q) >= self.min_dist for q in others)

    def _pick_elites(self, ranked):
        """Globale elite + de beste van elke andere soort die goed genoeg is (behoud van diversiteit)."""
        out = list(ranked[: self.elite])
        seen = {self._species(r["params"]) for r in out}
        for r in ranked:  # ranked is aflopend: per nieuwe soort de beste, ongeacht de rangorde
            if len(out) >= self.elite + self.species_keep:
                break
            sp = self._species(r["params"])
            if sp not in seen:
                out.append(r)
                seen.add(sp)
        return out

    # ------------------------------------------------------------------ operator-leren (bandit)
    def _op_probs(self):
        floor = 0.06
        rates = {op: (self.op_stats.get(op, [0.0, 0.0])[1] + 1.0) / (self.op_stats.get(op, [0.0, 0.0])[0] + 3.0) for op in OPS}
        tot = sum(rates.values())
        return {op: floor + (1.0 - floor * len(OPS)) * rates[op] / tot for op in OPS}

    def _credit(self, op, win):
        t, w = self.op_stats.get(op, [0.0, 0.0])
        self.op_stats[op] = [t + 1.0, w + (1.0 if win else 0.0)]

    def _decay_ops(self, factor=0.97):
        for op in list(self.op_stats):
            t, w = self.op_stats[op]
            self.op_stats[op] = [t * factor, w * factor]

    # ------------------------------------------------------------------ hoofdlus
    def run(self, promote=True, seed=None, generations=None, population=None, time_budget=None):
        if seed is not None:
            self.rng = random.Random(seed)
        m, e = self.m, self.e
        t_start = time.time()
        gens = int(generations or self.generations)
        pop_n = int(population or self.pop_size)
        budget = float(time_budget or self.time_budget)
        self.op_stats = {k: list(v) for k, v in (self._state().get("ops") or {}).items() if k in OPS + ("immigrant",)}

        bundle = e._backtest_bundle()
        pm = bundle.get("pm") if isinstance(bundle, dict) else None
        if not isinstance(pm, dict) or not len(pm.get("ts", [])):
            return {"ok": False, "reason": "geen koersdata beschikbaar"}
        z = e._zones(pm)  # kan de hold-out vernieuwen als er genoeg nieuwe data is
        ctx = _Ctx(pm, z, self.n_blocks, t_start + budget)
        seeds, active = self.gather_seeds()

        # start: bestaande strategieën + alle modulesoorten, aangevuld met mutaties
        classic_seeds = [(p, o) for p, o in seeds if not o.startswith("module:")]
        module_seeds = [(p, o) for p, o in seeds if o.startswith("module:")]
        pop_items = classic_seeds[: max(4, int(pop_n * 0.35))] + module_seeds[: max(4, int(pop_n * 0.45))]
        known = [p for p, _ in pop_items]
        guard = 0
        while len(pop_items) < pop_n and guard < pop_n * 10:
            guard += 1
            parent = self.rng.choice(seeds)[0]
            child = self._mutate(parent, 0.10, 0.35)
            if self._distinct(child, known):
                pop_items.append((child, "mutatie"))
                known.append(child)
        results = [r for r in self._evaluate_many(ctx, pop_items) if r is not None]
        scale = 0.08
        gen_log = []
        for gen in range(1, gens + 1):
            if ctx.expired():
                break
            full = [r for r in results if r["stage"] == 2]
            ranked = sorted(full, key=lambda r: r["fitness"], reverse=True)
            if len(ranked) < 2:
                break
            counts = Counter(self._species(r["params"]) for r in ranked)
            elites = self._pick_elites(ranked)
            taken = [r["params"] for r in elites]
            median_fit = ranked[len(ranked) // 2]["fitness"]
            items = []  # (params, origin, operator, ouder-fitness)

            n_imm = int(round(pop_n * self.immigrant_pct))
            attempts = 0
            while len(items) < n_imm and attempts < pop_n * 6:
                attempts += 1
                child = self._random_individual(self.rng.choice(seeds)[0])
                if self._distinct(child, taken):
                    items.append((child, "immigrant", "immigrant", median_fit))
                    taken.append(child)
            probs = self._op_probs()
            attempts = 0
            while len(items) + len(elites) < pop_n and attempts < pop_n * 12 and not ctx.expired():
                attempts += 1
                op = self.rng.choices(OPS, weights=[probs[o] for o in OPS])[0]
                pa = self._select(ranked, counts)
                if op == "kruising":
                    pb = self._select(ranked, counts)
                    child = self._mutate(self._crossover(pa["params"], pb["params"]), scale, 0.2)
                    pf = (pa["fitness"] + pb["fitness"]) / 2.0
                elif op == "structuur":
                    child, pf = self._structural(pa["params"]), pa["fitness"]
                elif op == "module":
                    child, pf = self._module_jitter(pa["params"], scale), pa["fitness"]
                else:
                    child, pf = self._mutate(pa["params"], scale, 0.30), pa["fitness"]
                if not self._distinct(child, taken):
                    continue
                items.append((child, op, op, pf))
                taken.append(child)
            new = self._evaluate_many(ctx, [(c, o) for c, o, _, _ in items])

            self._decay_ops()
            wins = tries = 0
            for (c, o, op, pf), r in zip(items, new):
                if r is None:
                    continue
                win = r["stage"] == 2 and r["fitness"] > pf
                self._credit(op, win)
                if op in ("mutatie", "module", "kruising"):
                    tries += 1
                    wins += 1 if win else 0
            if tries:  # 1/5-succesregel voor de mutatiestap
                scale = min(0.20, max(0.03, scale * (1.2 if wins / tries > 0.2 else 0.82)))
            results = list(elites) + [r for r in new if r is not None]
            best = max((r for r in results if r["stage"] == 2), key=lambda r: r["fitness"], default=None)
            gen_log.append({"gen": gen, "best": round(best["fitness"], 3) if best else None, "evaluated": len(new),
                            "soorten": len({self._species(r["params"]) for r in results if r["stage"] == 2}),
                            "scale": round(scale, 3)})

        self._refine(ctx, max_evals=24)  # lokale verfijning van de beste

        archive = [r for r in ctx.cache.values() if r["stage"] == 2]
        archive.sort(key=lambda r: r["fitness"], reverse=True)
        inc = self._evaluate(ctx, active, "actief", full=True)
        verdict = self._judge(ctx, archive, inc)

        report = {
            "ok": True, "version": EVO_VERSION, "ts": m.now_iso(),
            "seeds": len(seeds), "evaluated": ctx.evals, "sim_calls": ctx.sim_calls,
            "seconds": round(time.time() - t_start, 1),
            "search_days": round(ctx.days_total, 1), "generations": gen_log,
            "incumbent": self._brief(inc), "champion": self._brief(verdict["champion"]) if verdict["champion"] else None,
            "improvement": verdict["ok"], "reasons": verdict["reasons"],
            "top": [self._brief(r) for r in archive[:5]],
            "species": self._species_table(archive),
            "operators": {op: {"kans": round(p, 3), "stats": [round(x, 1) for x in self.op_stats.get(op, [0, 0])]}
                          for op, p in self._op_probs().items()},
            "promoted_version": None, "gate": None, "bots": {},
        }

        if promote and verdict["ok"]:
            self._promote(report, verdict["champion"], bundle)

        try:
            self._evolve_bots(ctx, archive, report)
        except Exception as ex:
            m.log_swallowed("evo.bots", ex)
            report["bots"] = {"error": str(ex)}

        self._persist(report, archive, ctx)
        champ_sp = report["champion"]["species"] if report["champion"] else "-"
        e._say(
            f"Evolution Lab: {ctx.evals} strategieën getest in {report['seconds']}s | "
            f"beste fitness {report['top'][0]['fitness'] if report['top'] else '-'} ({report['top'][0]['species'] if report['top'] else '-'}) "
            f"vs actief {report['incumbent']['fitness']} | "
            + (f"VERBETERING bewezen ({champ_sp})" if verdict["ok"] else "geen bewezen verbetering: " + "; ".join(verdict["reasons"][:2]))
            + (f" -> kandidaat v{report['promoted_version']}" if report["promoted_version"] else "")
        )
        return report

    def _brief(self, r):
        if not r:
            return None
        return {
            "species": self._species(r["params"]),
            "fitness": round(r["fitness"], 3), "mean_m": round(r.get("mean_m", 0.0), 3),
            "std_m": round(r.get("std_m", 0.0), 3), "pos_blocks": r.get("pos_blocks"),
            "stress_m": round(r.get("stress_m", 0.0), 3), "dd": round(r.get("dd", 0.0), 2),
            "trades": r.get("trades"), "t": round(r.get("t_stat", 0.0), 2),
            "deflated_t": round(r.get("deflated_t", 0.0), 2), "origin": r.get("origin"),
            "params": r["params"],
        }

    def _species_table(self, archive):
        best = {}
        cnt = Counter()
        for r in archive:
            sp = self._species(r["params"])
            cnt[sp] += 1
            if sp not in best or r["fitness"] > best[sp]:
                best[sp] = r["fitness"]
        rows = [{"soort": sp, "beste_fitness": round(f, 3), "aantal": cnt[sp]} for sp, f in best.items()]
        rows.sort(key=lambda x: x["beste_fitness"], reverse=True)
        return rows[:10]

    # ------------------------------------------------------------------ verfijning
    def _refine(self, ctx, max_evals=24):
        full = [r for r in ctx.cache.values() if r["stage"] == 2]
        if not full:
            return
        best = max(full, key=lambda r: r["fitness"])
        evals = 0
        for _ in range(2):  # 2 sweeps
            improved = False
            for k in self._active_keys(best["params"]):
                lo, hi, _typ = self._bounds()[k]
                for sign in (+1, -1):
                    if ctx.expired() or evals >= max_evals:
                        return
                    c = dict(best["params"])
                    c[k] = self._clip(k, float(c[k]) + sign * (hi - lo) * 0.04)
                    c = self._san(c)
                    if self._hash(c) in ctx.cache:
                        continue
                    evals += 1
                    r = self._evaluate(ctx, c, "verfijning", full=True)
                    if r["fitness"] > best["fitness"]:
                        best, improved = r, True
            if not improved:
                break

    # ------------------------------------------------------------------ oordeel
    def _judge(self, ctx, archive, inc):
        reasons = []
        k = len(ctx.blocks)
        cands = [r for r in archive if self._dist(r["params"], inc["params"]) >= self.min_dist]
        if not cands:
            return {"ok": False, "champion": None, "reasons": ["geen afwijkende kandidaat gevonden"]}
        champ = cands[0]
        need_wins = int(math.ceil(2.0 * k / 3.0))
        wins = sum(1 for a, b in zip(champ["blocks"], inc["blocks"]) if a > b)
        checks = [
            (champ["fitness"] >= inc["fitness"] + self.min_improve,
             f"fitness {champ['fitness']:.2f} < actief {inc['fitness']:.2f} + marge {self.min_improve:.2f}"),
            (wins >= need_wins, f"wint slechts {wins}/{k} blokken van de actieve (nodig {need_wins})"),
            (champ["pos_blocks"] >= max(inc["pos_blocks"], int(math.ceil(k / 2.0))),
             f"slechts {champ['pos_blocks']}/{k} winstgevende blokken"),
            (champ["stress_m"] > 0, "verliest onder 2x kosten"),
            (champ.get("deflated_t", 0.0) > 0,
             f"t-waarde {champ['t_stat']:.2f} te laag na correctie voor {len(ctx.cache)} geteste strategieën"),
        ]
        for ok, why in checks:
            if not ok:
                reasons.append(why)
        return {"ok": not reasons, "champion": champ, "reasons": reasons}

    # ------------------------------------------------------------------ promotie (max 1 hold-out look)
    def _holdout_budget_open(self):
        try:
            looked = json.loads(self.e._get("holdout_looked_params", "[]") or "[]")
        except Exception as ex:
            self.m.log_swallowed("evo.looked", ex)
            looked = []
        return len(looked) < int(self.e.gate["max_holdout_looks"])

    def _promote(self, report, champ, bundle):
        e = self.e
        if self.max_validations < 1:
            report["reasons"].append("validatie uitgeschakeld (EVO_MAX_VALIDATIONS=0)")
            return
        if e._strategy_exists(champ["params"]):
            report["reasons"].append("kandidaat bestaat al")
            return
        if not self._holdout_budget_open():
            report["reasons"].append("hold-out-budget op: kandidaat niet gevalideerd, geen look verbruikt")
            return
        gate = e.validate_candidate(champ["params"], bundle=bundle, fail_fast=True)
        passed = bool(isinstance(gate, dict) and gate.get("passed"))
        report["gate"] = {"passed": passed, "reasons": list((gate or {}).get("reasons", []))[:4]}
        if passed:
            ho = gate.get("holdout") if isinstance(gate.get("holdout"), dict) else {}
            v = e._insert_strategy(
                champ["params"], "candidate", "evolution", round(champ["fitness"], 3),
                {"candidate": self._brief(champ), "gate": gate},
                f"Evolution Lab ({self._species(champ['params'])}, {champ.get('origin')}): fitness {champ['fitness']:.2f}, "
                f"hold-out {_f(ho.get('net_pnl_pct')):+.2f}% ({_f(ho.get('trades')):.0f}t)",
                "EVO",
            )
            report["promoted_version"] = v

    # ------------------------------------------------------------------ toernooi-bots
    def _forward(self, bot_state):
        n = int(_f(bot_state.get("closed_trades")))
        pnl = _f(bot_state.get("realized_pnl"))
        return n, pnl / (n + 8.0)  # krimp naar 0 bij weinig trades

    def _evolve_bots(self, ctx, archive, report):
        e, m = self.e, self.m
        bots_state = json.loads(e._get("tournament_bots", "{}") or "{}")
        ids = list(m.TOURNAMENT_BOTS)
        cur = {b: e._bot_params(b, m.TOURNAMENT_BOTS[b]) for b in ids}
        fit = {b: self._evaluate(ctx, cur[b], f"bot:{b}", full=True) for b in ids}
        k = len(ctx.blocks)
        need_pos = int(math.ceil(2.0 * k / 3.0))

        def rank(vals):  # hoger = beter; geeft rangnummer 0 = beste
            order = sorted(vals, key=lambda b: vals[b], reverse=True)
            return {b: i for i, b in enumerate(order)}

        bt_rank = rank({b: fit[b]["fitness"] for b in ids})
        fw = {b: self._forward(bots_state.get(b, {})) for b in ids}
        fw_rank = rank({b: fw[b][1] for b in ids})
        have_fw = all(fw[b][0] >= self.bot_min_forward for b in ids)
        combined = {b: (0.5 * bt_rank[b] + 0.5 * fw_rank[b]) if have_fw else float(bt_rank[b]) for b in ids}
        order = sorted(ids, key=lambda b: combined[b])  # beste eerst
        worst = order[-1]

        st = self._state()
        last = st.get("last_replace", {}) or {}
        lineage = st.get("bot_lineage", {}) or {}
        now = time.time()
        overrides = json.loads(e._get("tournament_params", "{}") or "{}")
        out = {"replaced": None, "improved": [], "forward_used": have_fw}

        def others(b):
            return [cur[x] for x in ids if x != b]

        def eligible(r, ref_fit, b):
            return (r["pos_blocks"] >= need_pos and r["stress_m"] > 0 and r["fitness"] > 0.0
                    and r["fitness"] >= ref_fit + self.min_improve
                    and all(self._dist(r["params"], o) >= self.bot_min_dist for o in others(b)))

        def note(b, how, fitness):
            ln = lineage.setdefault(b, {"gen": 0, "history": []})
            ln["gen"] += 1
            ln["species"] = self._species(cur[b])
            ln["history"] = (ln.get("history", []) + [{"ts": m.now_iso(), "how": how, "species": self._species(cur[b]),
                                                        "fitness": round(fitness, 3)}])[-5:]

        # 1) zwakste bot vervangen door een bewezen betere, afwijkende strategie (liefst een nog niet vertegenwoordigde soort)
        clearly_bad = fit[worst]["fitness"] < 0 or fit[worst]["pos_blocks"] < int(math.ceil(k / 2.0))
        replace_ok = (now - _f(last.get("_any"))) >= self.bot_cooldown_sec  # max 1 vervanging per cooldown
        if (have_fw or clearly_bad) and replace_ok and (now - _f(last.get(worst))) >= self.bot_cooldown_sec:
            pool = [r for r in archive if eligible(r, fit[worst]["fitness"], worst)]
            if pool:
                other_species = {self._species(o) for o in others(worst)}
                pool.sort(key=lambda r: (self._species(r["params"]) not in other_species, r["fitness"]), reverse=True)
                new = pool[0]
                overrides[worst] = new["params"]
                cur[worst] = new["params"]
                last[worst] = now
                last["_any"] = now
                note(worst, "vervangen", new["fitness"])
                out["replaced"] = {"bot": worst, "fitness": round(new["fitness"], 3), "was": round(fit[worst]["fitness"], 3),
                                   "soort": self._species(new["params"])}
                e._say(f"Toernooi: {m.TOURNAMENT_BOTS[worst]['name']} vervangen door sterkere strategie "
                       f"({self._species(new['params'])}, fitness {new['fitness']:.2f})")

        # 2) overige bots: halve stap richting een beter gevonden buur van dezelfde soort
        for b in ids:
            if b == worst and out["replaced"]:
                continue
            if ctx.expired() or (now - _f(last.get(b))) < self.bot_cooldown_sec:
                continue
            sp = self._species(cur[b])
            near = [r for r in archive if self._species(r["params"]) == sp and self._dist(r["params"], cur[b]) <= 0.15
                    and r["fitness"] >= fit[b]["fitness"] + self.min_improve]
            if not near:
                continue
            target = near[0]["params"]
            blend = dict(cur[b])
            for key in self._active_keys(cur[b]):
                blend[key] = self._clip(key, 0.5 * float(cur[b][key]) + 0.5 * float(target[key]))
            blend = self._san(blend)
            if self._dist(blend, cur[b]) < self.min_dist:
                continue
            r = self._evaluate(ctx, blend, f"bot-stap:{b}", full=True)
            if (r["fitness"] > fit[b]["fitness"] + self.min_improve / 2.0 and r["pos_blocks"] >= int(math.ceil(k / 2.0))
                    and r["stress_m"] > 0
                    and all(self._dist(r["params"], o) >= self.min_dist for o in others(b))):
                overrides[b] = r["params"]
                cur[b] = r["params"]
                last[b] = now
                note(b, "verbeterd", r["fitness"])
                out["improved"].append({"bot": b, "fitness": round(r["fitness"], 3), "was": round(fit[b]["fitness"], 3)})

        out["soorten"] = {b: self._species(cur[b]) for b in ids}
        if overrides:
            e._set("tournament_params", json.dumps(overrides))
            e._bot_params_cache = None  # forceer herladen
        st["last_replace"] = last
        st["bot_lineage"] = lineage
        self._save_state(st)
        report["bots"] = out

    # ------------------------------------------------------------------ opslag
    def _persist(self, report, archive, ctx):
        st = self._state()
        hof = []
        for r in archive[: self.hof_size * 3]:
            if all(self._dist(r["params"], h["params"]) >= self.min_dist for h in hof):
                hof.append({"params": r["params"], "fitness": round(r["fitness"], 3), "ts": report["ts"],
                            "origin": r.get("origin")})
            if len(hof) >= self.hof_size:
                break
        st["hof"] = hof
        st["ops"] = {k: [round(v[0], 3), round(v[1], 3)] for k, v in self.op_stats.items()}
        st["runs"] = int(st.get("runs", 0)) + 1
        st["trials_total"] = int(st.get("trials_total", 0)) + ctx.evals
        st["last_run"] = report["ts"]
        compact = dict(report)
        compact["top"] = [{k: v for k, v in t.items() if k != "params"} for t in report["top"]]
        st["last_report"] = compact
        self._save_state(st)

    def get_state(self):
        st = self._state()
        return {
            "enabled": True,
            "version": EVO_VERSION,
            "runs": st.get("runs", 0),
            "trials_total": st.get("trials_total", 0),
            "last_run": st.get("last_run"),
            "hof_size": len(st.get("hof", [])),
            "hof_soorten": sorted({self._species(h["params"]) for h in st.get("hof", []) if "params" in h}),
            "operators": st.get("ops", {}),
            "bot_lineage": st.get("bot_lineage", {}),
            "last_report": st.get("last_report"),
        }
