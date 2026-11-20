import asyncio
import json
import urllib.request
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response

from engine import TradingEngine

engine = TradingEngine()
SCAN_INTERVAL = 60
DEFAULT_MARKETS = ["BTC-EUR", "ETH-EUR", "SOL-EUR", "XRP-EUR"]
_MARKETS_CACHE: list[str] = []


async def loop():
    first = True
    while True:
        try:
            await asyncio.to_thread(engine.scan)
        except Exception as e:
            engine._say(f"Scan fout: {e}")
        if first or not getattr(engine, "_candidate_done", False):
            first = False
            try:
                engine._candidate_done = bool(await asyncio.to_thread(engine.ensure_v2_candidate) or True)
            except Exception as e:
                engine._say(f"V2 kandidaat mislukt (nieuwe poging volgende ronde): {e}")
        await asyncio.sleep(SCAN_INTERVAL)


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(loop())
    yield
    task.cancel()


app = FastAPI(title="Bitvavo Trading Engine", lifespan=lifespan)


def _fetch_json(url: str, timeout: int = 12):
    req = urllib.request.Request(url, headers={"User-Agent": "BitvavoTradingEngine/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_all_eur_markets() -> list[str]:
    global _MARKETS_CACHE
    if _MARKETS_CACHE:
        return _MARKETS_CACHE
    try:
        raw = _fetch_json("https://api.bitvavo.com/v2/markets", timeout=12)
        markets = []
        for item in raw:
            m = str(item.get("market", "")).upper()
            status = str(item.get("status", "")).lower()
            if m.endswith("-EUR") and "SHIB" not in m and status in ("trading", ""):
                markets.append(m)
        markets = sorted(set(markets))
        if markets:
            prioritized = [m for m in DEFAULT_MARKETS if m in markets]
            rest = [m for m in markets if m not in prioritized]
            _MARKETS_CACHE = prioritized + rest
            return _MARKETS_CACHE
    except Exception:
        pass
    return DEFAULT_MARKETS


def _is_allowed_market(market: str) -> bool:
    m = market.upper()
    if "SHIB" in m or not m.endswith("-EUR"):
        return False
    return m in _get_all_eur_markets()


def _get_candles(market: str, interval: str, limit: int = 120):
    for fn_name in ("get_candles", "fetch_candles", "_candles", "_get_candles"):
        fn = getattr(engine, fn_name, None)
        if callable(fn):
            try:
                res = fn(market, interval, limit)
                if res:
                    return res
            except TypeError:
                try:
                    res = fn(market, interval)
                    if res:
                        return res
                except Exception:
                    pass
            except Exception:
                pass

    iv = "4h" if interval == "4h" else "15m"
    raw = _fetch_json(f"https://api.bitvavo.com/v2/{market}/candles?interval={iv}&limit={limit}", timeout=12)
    rows = list(reversed(raw))
    return [
        {
            "ts": r[0],
            "open": float(r[1]),
            "high": float(r[2]),
            "low": float(r[3]),
            "close": float(r[4]),
            "volume": float(r[5]),
        }
        for r in rows
    ]


@app.get("/api/markets")
async def api_markets():
    markets = await asyncio.to_thread(_get_all_eur_markets)
    return {"markets": markets, "count": len(markets)}


@app.get("/api/status")
def status():
    return engine.status()


@app.post("/api/scan")
@app.get("/api/scan")
async def scan():
    await asyncio.to_thread(engine.scan)
    return engine.status()


@app.post("/api/buy/{market}")
async def manual_buy(market: str):
    m = market.upper()
    if not _is_allowed_market(m):
        raise HTTPException(400, f"Markt {m} niet toegestaan of SHIB-EUR uitgesloten")
    for fn_name in ("manual_buy", "buy_market", "open_manual_position", "enter_trade"):
        fn = getattr(engine, fn_name, None)
        if callable(fn):
            try:
                res = await asyncio.to_thread(fn, m)
                return {"ok": True, "market": m, "result": res}
            except Exception as e:
                raise HTTPException(400, str(e))
    raise HTTPException(501, "Handmatige koopfunctie ontbreekt in engine.py")


@app.post("/api/sell/{market}")
async def manual_sell(market: str):
    m = market.upper()
    for fn_name in ("manual_sell", "close_position", "sell_market", "exit_trade"):
        fn = getattr(engine, fn_name, None)
        if callable(fn):
            try:
                res = await asyncio.to_thread(fn, m)
                return {"ok": True, "market": m, "result": res}
            except Exception as e:
                raise HTTPException(400, str(e))
    raise HTTPException(501, "Handmatige verkoopfunctie ontbreekt in engine.py")


@app.get("/api/candles")
async def api_candles(market: str = "BTC-EUR", interval: str = "15m"):
    m = market.upper()
    if not _is_allowed_market(m):
        raise HTTPException(400, "Ongeldige of uitgesloten markt")
    iv = "4h" if interval == "4h" else "15m"
    try:
        candles = await asyncio.to_thread(_get_candles, m, iv, 120)
    except Exception as e:
        raise HTTPException(502, f"Kan candles niet ophalen: {e}")

    st = engine.status()
    open_pos = next((t for t in st.get("open_trades", []) if t.get("market") == m), None)
    return {"market": m, "interval": iv, "candles": candles, "open_trade": open_pos}


@app.post("/api/research")
@app.get("/api/research")
async def research():
    try:
        return await asyncio.to_thread(engine.propose_ai_improvement)
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(502, f"Research mislukt: {e}")


@app.post("/api/approve/{version}")
def approve(version: int):
    if not engine.approve(version):
        raise HTTPException(404, "Versie niet gevonden")
    return {"approved": version}


@app.get("/manifest.json")
def manifest():
    return JSONResponse(
        {
            "name": "Bitvavo Trading Engine",
            "short_name": "Bitvavo Bot",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#0f1218",
            "theme_color": "#0f1218",
            "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any"}],
        }
    )


@app.get("/icon.svg")
def icon_svg():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
        '<rect width="128" height="128" rx="28" fill="#181d27"/>'
        '<polyline points="20,84 48,58 72,72 108,36" fill="none" stroke="#3ddc84" '
        'stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="108" cy="36" r="8" fill="#2f6bff"/></svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/healthz")
def health():
    return {"ok": True}


PAGE = r"""<!doctype html><html lang="nl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#0f1218">
<link rel="manifest" href="/manifest.json">
<link rel="icon" href="/icon.svg" type="image/svg+xml">
<title>Trading Engine</title>
<style>
*{box-sizing:border-box}body{margin:0;font-family:system-ui,sans-serif;background:#0f1218;color:#e8ecf2;padding:12px;max-width:760px;margin:auto}
h1{font-size:18px;margin:6px 0;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
h2{font-size:14px;color:#8b95a7;text-transform:uppercase;letter-spacing:.05em;margin:18px 0 8px}
.nav{display:flex;gap:8px;margin-bottom:10px}
.nav a{text-decoration:none;color:#cfd6e4;background:#181d27;padding:8px 14px;border-radius:10px;font-size:14px;font-weight:600}
.nav a.active{background:#2f6bff;color:#fff}
.card{background:#181d27;border-radius:12px;padding:12px;margin-bottom:10px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}.big{font-size:24px;font-weight:700}.sub{color:#8b95a7;font-size:12px}
.up{color:#3ddc84}.down{color:#ff5c6c}
.row{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:8px 0;border-bottom:1px solid #232a38;font-size:14px}
.row:last-child{border:0}
button{background:#2f6bff;color:#fff;border:0;border-radius:10px;padding:12px;font-size:15px;width:100%;margin-top:6px;cursor:pointer}
button.alt{background:#2a3244}button.mini{width:auto;margin:0;padding:6px 10px;font-size:12px;border-radius:8px}
button.buy{background:#196f3d}button.sell{background:#8b2635}.actions{display:flex;gap:6px;align-items:center}
.tag{font-size:11px;padding:2px 8px;border-radius:99px;background:#2a3244}.warn{background:#4a1d24;color:#ff9aa5}
.reg{font-size:11px;font-weight:700;padding:2px 7px;border-radius:6px;margin-left:6px}
.TREND{background:#12391f;color:#3ddc84}.RANGE{background:#1d2f52;color:#7aa7ff}.PAUSE{background:#4a3a14;color:#ffc857}
#banner{border-radius:12px;padding:10px 12px;margin-top:10px;font-size:13px;display:none}
#banner.ok{display:block;background:#12391f}#banner.busy{display:block;background:#1d2f52}#banner.err{display:block;background:#4a1d24}#banner pre{margin-top:6px;color:#cfd6e4}
.spin{display:inline-block;width:14px;height:14px;border:2px solid #fff4;border-top-color:#fff;border-radius:50%;animation:sp .8s linear infinite;vertical-align:-2px;margin-right:6px}
@keyframes sp{to{transform:rotate(360deg)}}button:disabled{opacity:.65;cursor:not-allowed}
.badge{background:#2a3244;border-radius:6px;padding:2px 8px;font-size:12px}pre{white-space:pre-wrap;font-size:11px;color:#8b95a7;margin:0}
input.search{width:100%;background:#0f1218;color:#e8ecf2;border:1px solid #2a3244;border-radius:8px;padding:8px 10px;font-size:13px;margin-bottom:8px}
.scroll{max-height:360px;overflow-y:auto}
</style></head><body>
<div class="nav"><a class="active" href="/">Dashboard</a><a href="/grafieken">Grafieken</a></div>
<h1>Bitvavo Trading Engine <span class="badge" id="mode">LADEN</span></h1>
<div class="sub" id="scan">Status wordt opgehaald…</div><div id="halt"></div>
<div class="grid" style="margin-top:10px">
<div class="card"><div class="sub">Totaal vermogen</div><div class="big" id="eq">-</div><div class="sub" id="tot"></div></div>
<div class="card"><div class="sub">Resultaat vandaag</div><div class="big" id="day">-</div><div class="sub" id="cash"></div></div></div>
<button id="scanbtn" onclick="scan()">Nu scannen</button><div id="banner"></div>
<h2>Markten (<span id="mktCount">0</span> EUR-paren)</h2>
<div class="card">
<input class="search" id="mktFilter" placeholder="Zoek munt (bijv. BTC, ETH, ADA, LINK)…" oninput="renderMarkets()">
<div class="scroll" id="sig"><span class="sub">Markten laden…</span></div>
</div>
<h2>Open posities</h2><div class="card" id="open"><span class="sub">Geen open posities</span></div>
<h2>Gesloten trades</h2><div class="card" id="closed"><span class="sub">Nog geen trades</span></div>
<h2>AI-onderzoeker</h2><div class="card"><div class="sub" id="ai"></div>
<button class="alt" onclick="act('/api/research')">Nieuwe strategie laten voorstellen</button><div id="strats" style="margin-top:8px"></div></div>
<h2>Log</h2><div class="card"><pre id="log">Log laden…</pre></div>
<script>
const $=id=>document.getElementById(id);
const num=v=>isFinite(+v)?+v:0;
const eur=v=>'€'+num(v).toFixed(2);
const pc=v=>(num(v)>=0?'+':'')+num(v).toFixed(2)+'%';
const cl=v=>num(v)>=0?'up':'down';
const esc=s=>String(s==null?'':s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
let allMarkets=['BTC-EUR','ETH-EUR','SOL-EUR','XRP-EUR'];
let lastSignals={};

async function act(u){try{const r=await fetch(u,{method:'POST'});const d=await r.json();if(!r.ok)alert(d.detail||'Fout');else if(d.detail)alert(d.detail)}catch(e){alert(e)}load()}
async function buyCoin(m){if(confirm('Handmatige KOOP-order plaatsen voor '+m+'?'))await act('/api/buy/'+encodeURIComponent(m))}
async function sellCoin(m){if(confirm('Open positie voor '+m+' nu VERKOPEN / sluiten?'))await act('/api/sell/'+encodeURIComponent(m))}

async function scan(){const b=$('scanbtn'),bn=$('banner');b.disabled=true;b.innerHTML='<span class="spin"></span>Scannen…';
bn.className='busy';bn.textContent='Scan bezig: candles ophalen en regime bepalen…';
try{const r=await fetch('/api/scan',{method:'POST'});const s=await r.json();if(!r.ok)throw new Error(s.detail||r.status);
bn.className='ok';bn.innerHTML='<b>Scan voltooid</b> om '+new Date().toLocaleTimeString('nl-NL')+'<pre>'+esc((s.scan_log||[]).join('\n'))+'</pre>'}
catch(e){bn.className='err';bn.textContent='Scan mislukt: '+e.message}
b.disabled=false;b.textContent='Nu scannen';load()}

async function approve(v){if(confirm('Strategie v'+v+' activeren?')){await fetch('/api/approve/'+v,{method:'POST'});load()}}

function renderMarkets(){
const q=($('mktFilter').value||'').trim().toUpperCase();
const merged=Array.from(new Set([...Object.keys(lastSignals),...allMarkets])).filter(m=>!m.includes('SHIB'));
const filtered=q?merged.filter(m=>m.includes(q)):merged;
$('mktCount').textContent=filtered.length;
$('sig').innerHTML=filtered.map(m=>{
const x=lastSignals[m];
if(x&&x.error)return `<div class="row"><span>${esc(m)}</span><div class="actions"><span class="down">fout</span><button class="mini buy" onclick="buyCoin('${esc(m)}')">Koop</button></div></div>`;
if(x){
return `<div class="row"><span>${esc(m)}${x.regime?`<span class="reg ${esc(x.regime)}">${esc(x.regime)}</span>`:''}<br><span class="sub">RSI ${x.rsi!=null?x.rsi:'-'}${x.adx!=null?' · ADX '+x.adx:''}${x.reason?' · '+esc(x.reason):''}</span></span><div class="actions"><span>${eur(x.price)} <span class="tag ${x.signal=='KOOP'?'up':''}">${esc(x.signal||'-')}</span></span><button class="mini buy" onclick="buyCoin('${esc(m)}')">Koop</button></div></div>`;
}
return `<div class="row"><span>${esc(m)}<br><span class="sub">Bitvavo EUR-markt</span></span><div class="actions"><a class="tag" style="text-decoration:none;color:#cfd6e4" href="/grafieken">Grafiek</a><button class="mini buy" onclick="buyCoin('${esc(m)}')">Koop</button></div></div>`;
}).join('')||'<div class="sub">Geen munten gevonden</div>';
}

async function loadMarketsList(){
try{
const r=await fetch('/api/markets?_='+Date.now());
const m=await r.json();
if(Array.isArray(m.markets)&&m.markets.length){allMarkets=m.markets;renderMarkets()}
}catch(e){}
}

async function load(){
try{
const r=await fetch('/api/status?_='+Date.now(),{cache:'no-store'});
const s=await r.json();
if(!r.ok){$('scan').textContent='Statusfout: '+(s.detail||r.status);return}
$('mode').textContent=s.mode==='paper'?'PAPER':'LIVE';
$('scan').textContent='Laatste scan: '+(s.last_scan?new Date(s.last_scan).toLocaleTimeString('nl-NL'):'nog niet')+' · strategie v'+(s.active_version??'-');
$('halt').innerHTML=s.halted?'<div class="card warn">Daglimiet van -'+s.max_daily_loss_pct+'% bereikt: handel gestopt tot morgen.</div>':'';
$('eq').textContent=eur(s.equity);
$('tot').innerHTML='<span class="'+cl(s.pnl_total_pct)+'">'+pc(s.pnl_total_pct)+'</span> sinds start ('+eur(s.start_capital)+')';
$('day').innerHTML='<span class="'+cl(s.pnl_today_pct)+'">'+pc(s.pnl_today_pct)+'</span>';
$('cash').textContent='Beschikbaar '+eur(s.cash);
lastSignals=s.signals||{};
renderMarkets();
const opens=Array.isArray(s.open_trades)?s.open_trades:[];
$('open').innerHTML=opens.map(t=>{const p=(lastSignals[t.market]||{}).price??t.entry_price;const pl=(num(p)-num(t.entry_price))*num(t.qty);
return `<div class="row"><span>${esc(t.market)}<br><span class="sub">instap ${eur(t.entry_price)} · stop ${eur(t.stop_price??t.stop)}${t.regime?' · '+esc(t.regime):''}</span></span><div class="actions"><span class="${cl(pl)}">${eur(pl)}</span><button class="mini sell" onclick="sellCoin('${esc(t.market)}')">Verkoop</button></div></div>`}).join('')||'<div class="sub">Geen open posities</div>';
const closed=Array.isArray(s.closed_trades)?s.closed_trades:[];
$('closed').innerHTML=closed.slice(0,8).map(t=>`<div class="row"><span>${esc(t.market)}<br><span class="sub">${esc(t.reason||'')}</span></span><span class="${cl(t.pnl_eur)}">${eur(t.pnl_eur)}</span></div>`).join('')||'<div class="sub">Nog geen trades</div>';
$('ai').textContent=s.gemini_configured?'Gemini voorstellen worden nooit automatisch geactiveerd.':'GEMINI_API_KEY ontbreekt: stel deze in bij de variabelen.';
const strats=Array.isArray(s.strategies)?s.strategies:[];
$('strats').innerHTML=strats.filter(x=>x.status!=='retired').map(x=>{const bt=x.backtest&&x.backtest.candidate,o=bt?bt.out_of_sample:null,i=bt?bt.in_sample:null;
const m=q=>q?`${q.trades} trades · winrate ${q.win_rate}% · maxDD ${q.max_dd_pct}% · PF ${q.profit_factor==null?'n.v.t.':q.profit_factor} · netto €${q.net_pnl_eur}`:'';
return `<div class="row"><span>${esc(x.label||'v'+x.version)} <span class="tag">${esc(x.status)}</span><br><span class="sub">${esc(x.rationale||'')}${o?'<br>Out-of-sample: '+m(o)+(o.trades<10?' (weinig data)':'')+'<br>In-sample: '+m(i):''}</span></span>${x.status==='candidate'?`<button style="width:auto;margin:0;padding:8px 12px" onclick="approve(${x.version})">Goedkeuren</button>`:''}</div>`}).join('');
const logs=Array.isArray(s.log)?s.log:[];
$('log').textContent=logs.slice().reverse().join('\n');
}catch(e){$('scan').textContent='Fout bij ophalen status: '+e.message}
}
renderMarkets();loadMarketsList();load();setInterval(load,15000);
</script></body></html>"""

CHARTS_PAGE = r"""<!doctype html><html lang="nl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#0f1218">
<link rel="manifest" href="/manifest.json">
<link rel="icon" href="/icon.svg" type="image/svg+xml">
<title>Grafieken — Trading Engine</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
*{box-sizing:border-box}body{margin:0;font-family:system-ui,sans-serif;background:#0f1218;color:#e8ecf2;padding:12px;max-width:760px;margin:auto}
h1{font-size:18px;margin:6px 0}.sub{color:#8b95a7;font-size:12px}
.nav{display:flex;gap:8px;margin-bottom:10px}
.nav a{text-decoration:none;color:#cfd6e4;background:#181d27;padding:8px 14px;border-radius:10px;font-size:14px;font-weight:600}
.nav a.active{background:#2f6bff;color:#fff}.card{background:#181d27;border-radius:12px;padding:12px;margin-bottom:10px}
.controls{display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap}
select{background:#181d27;color:#e8ecf2;border:1px solid #2a3244;border-radius:10px;padding:8px 12px;font-size:14px;max-width:100%}
button.ivbtn{width:auto;margin:0;padding:8px 14px;font-size:13px;background:#181d27;color:#cfd6e4;border:1px solid #2a3244;border-radius:10px;cursor:pointer}
button.ivbtn.active{background:#2f6bff;color:#fff;border-color:#2f6bff}
</style></head><body>
<div class="nav"><a href="/">Dashboard</a><a class="active" href="/grafieken">Grafieken</a></div>
<h1>Grafieken &amp; Indicatoren</h1>
<div class="controls">
<select id="coin" onchange="drawChart()"><option value="BTC-EUR">BTC-EUR</option></select>
<button class="ivbtn active" id="iv15m" onclick="setIv('15m')">15m</button>
<button class="ivbtn" id="iv4h" onclick="setIv('4h')">4h</button>
</div>
<div class="card" id="posInfo"><span class="sub">Laden…</span></div>
<div class="card"><canvas id="priceChart" height="220"></canvas></div>
<div class="card"><div class="sub" style="margin-bottom:6px">RSI (14)</div><canvas id="rsiChart" height="90"></canvas></div>
<script>
let iv='15m', pChart=null, rChart=null;
function setIv(v){iv=v;document.getElementById('iv15m').classList.toggle('active',v==='15m');document.getElementById('iv4h').classList.toggle('active',v==='4h');drawChart()}
function ema(arr,p){const k=2/(p+1);let out=[],prev=null;for(const x of arr){prev=prev==null?x:x*k+prev*(1-k);out.push(prev)}return out}
function rsi(closes,p=14){let out=Array(closes.length).fill(null),gains=0,losses=0;
for(let i=1;i<closes.length;i++){const d=closes[i]-closes[i-1],g=d>0?d:0,l=d<0?-d:0;
if(i<=p){gains+=g;losses+=l;if(i===p){let ag=gains/p,al=losses/p;out[i]=al===0?100:100-(100/(1+ag/al))}}
else{gains=(gains*(p-1)+g)/p;losses=(losses*(p-1)+l)/p;out[i]=losses===0?100:100-(100/(1+gains/losses))}}return out}
function bollinger(closes,p=20,mult=2){return closes.map((_,i)=>{if(i<p-1)return {u:null,l:null};
const sl=closes.slice(i-p+1,i+1),mean=sl.reduce((a,b)=>a+b,0)/p;
const sd=Math.sqrt(sl.reduce((a,b)=>a+(b-mean)**2,0)/p);
return {u:mean+mult*sd,l:mean-mult*sd}})}
async function initCoins(){try{const m=await (await fetch('/api/markets')).json();
if(Array.isArray(m.markets)&&m.markets.length){document.getElementById('coin').innerHTML=m.markets.map(x=>`<option value="${x}">${x}</option>`).join('')}}catch(e){}drawChart()}
async function drawChart(){
const m=document.getElementById('coin').value;
const r=await fetch(`/api/candles?market=${encodeURIComponent(m)}&interval=${iv}`);
const data=await r.json();if(!r.ok){document.getElementById('posInfo').textContent=data.detail||'Fout';return}
const cs=data.candles||[];
const labels=cs.map(x=>new Date(x.ts).toLocaleTimeString('nl-NL',{hour:'2-digit',minute:'2-digit'}));
const closes=cs.map(x=>x.close),ema20=ema(closes,20),ema50=ema(closes,50),bb=bollinger(closes,20,2),rVals=rsi(closes,14);
const pos=data.open_trade;
document.getElementById('posInfo').innerHTML=pos
  ? `<b>Open positie ${m}:</b> instap €${Number(pos.entry_price).toFixed(2)} · stop €${Number(pos.stop_price||pos.stop||0).toFixed(2)}`
  : `<span class="sub">Geen open positie op ${m}</span>`;
const extraDs=[];
if(pos){
  extraDs.push({label:'Instap',data:Array(closes.length).fill(pos.entry_price),borderColor:'#3ddc84',borderDash:[5,5],pointRadius:0,borderWidth:1.5});
  const stp=pos.stop_price||pos.stop;
  if(stp)extraDs.push({label:'Stop',data:Array(closes.length).fill(stp),borderColor:'#ff5c6c',borderDash:[4,4],pointRadius:0,borderWidth:1.5});
}
if(pChart)pChart.destroy();
pChart=new Chart(document.getElementById('priceChart'),{type:'line',data:{labels,datasets:[
  {label:'Koers',data:closes,borderColor:'#e8ecf2',pointRadius:0,borderWidth:2},
  {label:'EMA 20',data:ema20,borderColor:'#2f6bff',pointRadius:0,borderWidth:1.3},
  {label:'EMA 50',data:ema50,borderColor:'#ffc857',pointRadius:0,borderWidth:1.3},
  {label:'BB Boven',data:bb.map(b=>b.u),borderColor:'#7aa7ff66',pointRadius:0,borderWidth:1},
  {label:'BB Onder',data:bb.map(b=>b.l),borderColor:'#7aa7ff66',pointRadius:0,borderWidth:1},
  ...extraDs
]},options:{responsive:true,interaction:{mode:'index',intersect:false},plugins:{legend:{labels:{color:'#cfd6e4',boxWidth:12}}},scales:{x:{ticks:{color:'#8b95a7',maxTicksLimit:8}},y:{ticks:{color:'#8b95a7'}}}}});
if(rChart)rChart.destroy();
rChart=new Chart(document.getElementById('rsiChart'),{type:'line',data:{labels,datasets:[
  {label:'RSI 14',data:rVals,borderColor:'#c084fc',pointRadius:0,borderWidth:1.6}
]},options:{responsive:true,plugins:{legend:{labels:{color:'#cfd6e4',boxWidth:12}}},scales:{x:{display:false},y:{min:0,max:100,ticks:{color:'#8b95a7'}}}}});
}
initCoins();
</script></body></html>"""


@app.get("/grafieken", response_class=HTMLResponse)
def grafieken():
    return CHARTS_PAGE


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE
