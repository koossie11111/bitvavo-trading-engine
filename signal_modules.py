"""Signaalmodules: extra instapstrategieën als evolueerbare "genen".

Eén bron van waarheid voor simulator, live-analyse en toernooi-bots: alle drie roepen `vote_entry()` aan,
zodat een strategie in de backtest exact dezelfde instapbeslissing neemt als live.

Modules (alle uit)
------------------
  klassiek  de bestaande TREND/RANGE-regels                             (familie volgt het regime)
  brk       Donchian-breakout: koers boven de hoogste hoogte van 6u of 18u  (TREND-familie)
  mom       relatieve sterkte: 12u-rendement sterk én beter dan BTC       (TREND-familie)
  sqz       Bollinger-squeeze-release: samengeknepen band, dan uitbraak   (TREND-familie)
  rev       RSI(2)/IBS-capitulatie: extreme korte dip onder het midden    (RANGE-familie)

Stemming: een strategie schakelt een deelverzameling modules in en eist dat minstens `vote_min` ervan tegelijk
afgaan. Zo kan evolutie zowel losse modules als combinaties ("brk+mom, 2 moeten het eens zijn") ontdekken.
De uitstap/risicoregels blijven die van de familie (TREND of RANGE), dus alles wat daar al op draait blijft gelden.

Standaardwaarden = alleen "klassiek" aan: bestaande strategieën gedragen zich daardoor exact als voorheen.
Alle indicatoren gebruiken alleen gesloten, voorgaande data (geen look-ahead) en vensters van maximaal 80 bars,
zodat de 100 candles die live worden opgehaald genoeg zijn en live gelijk is aan de backtest.
"""
import numpy as np

# Kolommen die achter de bestaande PM_COLS komen (volgorde = volgorde in de mv-tuple)
MODULE_COLS = ["hh24", "hh72", "roc48", "rs48", "bbw_r1", "bbu", "rsi_fast", "ibs"]
I_HH24, I_HH72, I_ROC48, I_RS48, I_BBW, I_BBU, I_RSI2, I_IBS = range(8)

# Waarde als een indicator nog niet berekend kan worden (module vuurt dan nooit)
MODULE_SENTINEL = {
    "hh24": 1e18, "hh72": 1e18, "roc48": 0.0, "rs48": 0.0, "bbw_r1": 99.0, "bbu": 1e18, "rsi_fast": 50.0, "ibs": 0.5,
}

MODULES = ("brk", "mom", "sqz", "rev")
FLAG_GENES = ("w_classic", "w_brk", "w_mom", "w_sqz", "w_rev")
FAMILY = {"klassiek": None, "brk": "TREND", "mom": "TREND", "sqz": "TREND", "rev": "RANGE"}

MODULE_DEFAULTS = {
    "w_classic": 1, "w_brk": 0, "w_mom": 0, "w_sqz": 0, "w_rev": 0, "vote_min": 1,
    "brk_win": 0, "brk_vol": 1.4, "brk_adx": 18.0,
    "mom_roc": 3.0, "mom_rs": 1.0, "mom_rsi_max": 72.0,
    "sqz_ratio": 1.25, "sqz_vol": 1.3,
    "rev_rsi2": 10.0, "rev_ibs": 0.20, "rev_below": 1.0,
}

MODULE_BOUNDS = {
    "w_classic": (0, 1, int), "w_brk": (0, 1, int), "w_mom": (0, 1, int), "w_sqz": (0, 1, int), "w_rev": (0, 1, int),
    "vote_min": (1, 3, int),
    "brk_win": (0, 1, int), "brk_vol": (1.0, 3.0, float), "brk_adx": (12.0, 30.0, float),
    "mom_roc": (1.5, 9.0, float), "mom_rs": (0.0, 4.0, float), "mom_rsi_max": (60.0, 80.0, float),
    "sqz_ratio": (1.05, 1.6, float), "sqz_vol": (1.0, 2.5, float),
    "rev_rsi2": (3.0, 25.0, float), "rev_ibs": (0.05, 0.35, float), "rev_below": (0.3, 3.0, float),
}

MODULE_PARAMS = {
    "brk": ("brk_win", "brk_vol", "brk_adx"),
    "mom": ("mom_roc", "mom_rs", "mom_rsi_max"),
    "sqz": ("sqz_ratio", "sqz_vol"),
    "rev": ("rev_rsi2", "rev_ibs", "rev_below"),
}


# ---------------------------------------------------------------------------------- indicatoren
def add_module_columns(df):
    """Voegt hh24, hh72, roc48, rs48 en bbw_r1 toe (bbu, rsi_fast en ibs bestaan al in add_v2_indicators).

    rs48 is hier een placeholder (= roc48); de backtest en de live-analyse vervangen hem door
    roc48 min het 48-bars rendement van BTC.
    """
    high, close = df["high"], df["close"]
    df["hh24"] = high.rolling(24).max().shift(1)
    df["hh72"] = high.rolling(72).max().shift(1)
    df["roc48"] = (close / close.shift(48) - 1.0) * 100.0
    df["rs48"] = df["roc48"]
    bbw = (df["bbu"] - df["bbl"]) / df["bbm"].replace(0, np.nan) * 100.0
    ratio = bbw / bbw.rolling(60).min().replace(0, np.nan)
    df["bbw_r1"] = ratio.shift(1)
    return df


def fill_module_sentinels(df):
    for col, val in MODULE_SENTINEL.items():
        if col in df.columns:
            df[col] = df[col].fillna(val)
    return df


# ---------------------------------------------------------------------------------- genen
def on(p, key):
    try:
        return float(p.get(key, MODULE_DEFAULTS.get(key, 0))) >= 0.5
    except (TypeError, ValueError):
        return False


def enabled_voters(p):
    out = []
    if on(p, "w_classic"):
        out.append("klassiek")
    for m in MODULES:
        if on(p, f"w_{m}"):
            out.append(m)
    return out


def uses_modules(p):
    """False = bestaand gedrag (alleen klassiek, geen stemming); dan wordt de module-code overgeslagen."""
    return (not on(p, "w_classic")) or any(on(p, f"w_{m}") for m in MODULES)


def repair_module_genes(p):
    """Zet vlaggen op 0/1, zorgt dat er minstens één stemmer is en dat vote_min haalbaar is."""
    for k in FLAG_GENES:
        p[k] = 1 if on(p, k) else 0
    if not enabled_voters(p):
        p["w_classic"] = 1
    n = len(enabled_voters(p))
    try:
        vm = int(round(float(p.get("vote_min", 1))))
    except (TypeError, ValueError):
        vm = 1
    p["vote_min"] = max(1, min(vm, n))
    return p


def canonical(p):
    """Zet parameters van uitgeschakelde modules terug naar de standaard (voorkomt neutrale kopieën)."""
    q = dict(p)
    for m in MODULES:
        if not on(q, f"w_{m}"):
            for k in MODULE_PARAMS[m]:
                q[k] = MODULE_DEFAULTS[k]
    return q


def species(p):
    """Korte naam van de strategiesoort, bv. 'klassiek', 'brk', 'klassiek+mom@2'."""
    v = enabled_voters(p)
    name = "+".join(v)
    vm = int(round(float(p.get("vote_min", 1))))
    return f"{name}@{vm}" if (vm > 1 and len(v) > 1) else name


# ---------------------------------------------------------------------------------- signalen
def compile_entry(p):
    """Bouwt voor één strategie een snelle instapfunctie (drempels worden één keer uitgelezen).

    De functie krijgt (classic_reg, classic_ok, close, adx, rsi, vol_ratio, bbm, ema20, mv) en geeft
    (regime-familie, instap_ok, tag). Dit is de ENIGE implementatie van de module-regels: simulator,
    live-analyse en bots gebruiken allemaal deze functie.
    """
    voters = enabled_voters(p)
    classic_on = "klassiek" in voters
    need = max(1, min(int(round(float(p.get("vote_min", 1)))), max(1, len(voters))))
    use_brk, use_mom, use_sqz, use_rev = (on(p, f"w_{m}") for m in MODULES)
    brk72 = on(p, "brk_win")
    brk_vol, brk_adx = float(p["brk_vol"]), float(p["brk_adx"])
    mom_roc, mom_rs, mom_rsi = float(p["mom_roc"]), float(p["mom_rs"]), float(p["mom_rsi_max"])
    sqz_ratio, sqz_vol = float(p["sqz_ratio"]), float(p["sqz_vol"])
    rev_rsi2, rev_ibs, rev_below = float(p["rev_rsi2"]), float(p["rev_ibs"]), 1.0 - float(p["rev_below"]) / 100.0

    def fn(classic_reg, classic_ok, close, adx, rsi, vol_ratio, bbm, ema20, mv):
        n = 0
        first = None
        tags = []
        if classic_on and classic_ok:
            n += 1
            first = classic_reg
            tags.append("klassiek")
        if use_brk and close > (mv[I_HH72] if brk72 else mv[I_HH24]) and vol_ratio >= brk_vol \
                and adx >= brk_adx and rsi <= 80.0:
            n += 1
            first = first or "TREND"
            tags.append("brk")
        if use_mom and mv[I_ROC48] >= mom_roc and mv[I_RS48] >= mom_rs and rsi <= mom_rsi and close > ema20:
            n += 1
            first = first or "TREND"
            tags.append("mom")
        if use_sqz and mv[I_BBW] <= sqz_ratio and close > mv[I_BBU] and vol_ratio >= sqz_vol:
            n += 1
            first = first or "TREND"
            tags.append("sqz")
        if use_rev and mv[I_RSI2] <= rev_rsi2 and mv[I_IBS] <= rev_ibs and bbm > 0 and close <= bbm * rev_below:
            n += 1
            first = first or "RANGE"
            tags.append("rev")
        if n >= need:
            return first, True, "+".join(tags)
        return classic_reg, False, ""

    return fn


def vote_entry(p, classic_reg, classic_ok, close, adx, rsi, vol_ratio, bbm, ema20, mv, uptrend=True, breaker=False):
    """Beslist over een instap door de ingeschakelde stemmers samen te tellen (gebruikt door live en bots).

    Zonder modules en met klassiek aan is het resultaat gelijk aan (classic_reg, classic_ok). Net als de
    klassieke regels wordt er niet ingestapt bij een BTC-breaker of zonder uptrend.
    """
    if not enabled_voters(p):
        return classic_reg, bool(classic_ok), "klassiek"
    if breaker or not uptrend:
        return classic_reg, False, ""
    return compile_entry(p)(classic_reg, classic_ok, close, adx, rsi, vol_ratio, bbm, ema20, mv)
