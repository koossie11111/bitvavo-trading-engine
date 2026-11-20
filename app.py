import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from engine import TradingEngine

engine = TradingEngine()
SCAN_INTERVAL = 60


async def loop():
    first = True
    while True:
        try:
            await asyncio.to_thread(engine.scan)
        except Exception as e:  # keep the loop alive
            engine._say(f"Scan fout: {e}")
        if first or not engine._candidate_done:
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


@app.get("/api/status")
def status():
    return engine.status()


@app.post("/api/scan")
@app.get("/api/scan")
async def scan():
    await asyncio.to_thread(engine.scan)
    return engine.status()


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


@app.get("/healthz")
def health():
    return {"ok": True}


PAGE = """<!doctype html><html lang="nl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Trading Engine</title>
<style>
*{box-sizing:border-box}body{margin:0;font-family:system-ui,sans-serif;background:#0f1218;color:#e8ecf2;padding:12px;max-width:720px;margin:auto}
h1{font-size:18px;margin:6px 0}h2{font-size:14px;color:#8b95a7;text-transform:uppercase;letter-spacing:.05em;margin:18px 0 8px}
.card{background:#181d27;border-radius:12px;padding:12px;margin-bottom:10px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}.big{font-size:24px;font-weight:700}.sub{color:#8b95a7;font-size:12px}
.up{color:#3ddc84}.down{color:#ff5c6c}.row{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #232a38;font-size:14px}
.row:last-child{border:0}button{background:#2f6bff;color:#fff;border:0;border-radius:10px;padding:12px;font-size:15px;width:100%;margin-top:6px}
button.alt{background:#2a3244}.tag{font-size:11px;padding:2px 8px;border-radius:99px;background:#2a3244}.warn{background:#4a1d24;color:#ff9aa5}
.reg{font-size:11px;font-weight:700;padding:2px 7px;border-radius:6px;margin-left:6px}.TREND{background:#12391f;color:#3ddc84}.RANGE{background:#1d2f52;color:#7aa7ff}.PAUSE{background:#4a3a14;color:#ffc857}
#banner{border-radius:12px;padding:10px 12px;margin-top:10px;font-size:13px;display:none}#banner.ok{display:block;background:#12391f}#banner.busy{display:block;background:#1d2f52}#banner.err{display:block;background:#4a1d24}#banner pre{margin-top:6px;color:#cfd6e4}
.spin{display:inline-block;width:14px;height:14px;border:2px solid #fff4;border-top-color:#fff;border-radius:50%;animation:sp .8s linear infinite;vertical-align:-2px;margin-right:6px}@keyframes sp{to{transform:rotate(360deg)}}button:disabled{opacity:.7}
.badge{background:#2a3244;border-radius:6px;padding:2px 8px;font-size:12px}pre{white-space:pre-wrap;font-size:11px;color:#8b95a7;margin:0}
</style></head><body>
<h1>Bitvavo Trading Engine <span class="badge" id="mode"></span></h1>
<div class="sub" id="scan"></div><div id="halt"></div>
<div class="grid" style="margin-top:10px">
<div class="card"><div class="sub">Totaal vermogen</div><div class="big" id="eq">-</div><div class="sub" id="tot"></div></div>
<div class="card"><div class="sub">Resultaat vandaag</div><div class="big" id="day">-</div><div class="sub" id="cash"></div></div></div>
<button id="scanbtn" onclick="scan()">Nu scannen</button><div id="banner"></div>
<h2>Markten</h2><div class="card" id="sig"></div>
<h2>Open posities</h2><div class="card" id="open"></div>
<h2>Gesloten trades</h2><div class="card" id="closed"></div>
<h2>AI-onderzoeker</h2><div class="card"><div class="sub" id="ai"></div>
<button class="alt" onclick="act('/api/research')">Nieuwe strategie laten voorstellen</button><div id="strats" style="margin-top:8px"></div></div>
<h2>Log</h2><div class="card"><pre id="log"></pre></div>
<script>
const $=id=>document.getElementById(id),eur=v=>'€'+(+v).toFixed(2),pc=v=>(v>=0?'+':'')+(+v).toFixed(2)+'%',cl=v=>v>=0?'up':'down';
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
async function act(u){try{const r=await fetch(u,{method:'POST'});if(!r.ok){alert((await r.json()).detail||'Fout')}}catch(e){alert(e)}load()}
async function scan(){const b=$('scanbtn'),bn=$('banner');b.disabled=true;b.innerHTML='<span class="spin"></span>Scannen…';
bn.className='busy';bn.textContent='Scan bezig: candles ophalen en regime bepalen…';
try{const r=await fetch('/api/scan',{method:'POST'});const s=await r.json();if(!r.ok)throw new Error(s.detail||r.status);
bn.className='ok';bn.innerHTML='<b>Scan voltooid</b> om '+new Date().toLocaleTimeString('nl-NL')+'<pre>'+esc((s.scan_log||[]).join('\\n'))+'</pre>'}
catch(e){bn.className='err';bn.textContent='Scan mislukt: '+e.message}
b.disabled=false;b.textContent='Nu scannen';load()}
async function approve(v){if(confirm('Strategie v'+v+' activeren?')){await fetch('/api/approve/'+v,{method:'POST'});load()}}
async function load(){try{const s=await (await fetch('/api/status')).json();
$('mode').textContent=s.mode==='paper'?'PAPER':'LIVE';
$('scan').textContent='Laatste scan: '+(s.last_scan?new Date(s.last_scan).toLocaleTimeString('nl-NL'):'nog niet')+' · strategie v'+s.active_version;
$('halt').innerHTML=s.halted?'<div class="card warn">Daglimiet van -'+s.max_daily_loss_pct+'% bereikt: handel gestopt tot morgen.</div>':'';
$('eq').textContent=eur(s.equity);$('tot').innerHTML='<span class="'+cl(s.pnl_total_pct)+'">'+pc(s.pnl_total_pct)+'</span> sinds start ('+eur(s.start_capital)+')';
$('day').innerHTML='<span class="'+cl(s.pnl_today_pct)+'">'+pc(s.pnl_today_pct)+'</span>';$('cash').textContent='Beschikbaar '+eur(s.cash);
$('sig').innerHTML=Object.entries(s.signals).map(([m,x])=>x.error?`<div class="row"><span>${m}</span><span class="down">fout</span></div>`:
`<div class="row"><span>${m}${x.regime?`<span class="reg ${x.regime}">${x.regime}</span>`:''}<br><span class="sub">RSI ${x.rsi}${x.adx!=null?' · ADX '+x.adx:''}${x.reason?' · '+esc(x.reason):''}</span></span><span>${eur(x.price)} <span class="tag ${x.signal=='KOOP'?'up':''}">${x.signal}</span></span></div>`).join('')||'<div class="sub">Wacht op eerste scan…</div>';
$('open').innerHTML=s.open_trades.map(t=>{const p=(s.signals[t.market]||{}).price||t.entry_price,pl=(p-t.entry_price)*t.qty;
return `<div class="row"><span>${t.market}<br><span class="sub">instap ${eur(t.entry_price)} · stop ${eur(t.stop_price||t.stop)}${t.regime?' · '+t.regime:''}</span></span><span class="${cl(pl)}">${eur(pl)}</span></div>`}).join('')||'<div class="sub">Geen open posities</div>';
$('closed').innerHTML=s.closed_trades.slice(0,8).map(t=>`<div class="row"><span>${t.market}<br><span class="sub">${esc(t.reason||'')}</span></span><span class="${cl(t.pnl_eur)}">${eur(t.pnl_eur)}</span></div>`).join('')||'<div class="sub">Nog geen trades</div>';
$('ai').textContent=s.gemini_configured?'Gemini voorstellen worden nooit automatisch geactiveerd.':'GEMINI_API_KEY ontbreekt: stel deze in bij de variabelen.';
$('strats').innerHTML=s.strategies.filter(x=>x.status!=='retired').map(x=>{const bt=x.backtest&&x.backtest.candidate,o=bt?bt.out_of_sample:null,i=bt?bt.in_sample:null;
const m=q=>q?`${q.trades} trades · winrate ${q.win_rate}% · maxDD ${q.max_dd_pct}% · PF ${q.profit_factor==null?'n.v.t.':q.profit_factor} · netto €${q.net_pnl_eur}`:'';
return `<div class="row"><span>${esc(x.label||'v'+x.version)} <span class="tag">${x.status}</span><br><span class="sub">${esc(x.rationale||'')}${o?'<br>Out-of-sample: '+m(o)+(o.trades<10?' (weinig data)':'')+'<br>In-sample: '+m(i):''}</span></span>${x.status==='candidate'?`<button style="width:auto;margin:0;padding:8px 12px" onclick="approve(${x.version})">Goedkeuren</button>`:''}</div>`}).join('');
$('log').textContent=s.log.slice().reverse().join('\\n')}catch(e){}}
load();setInterval(load,15000);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE
