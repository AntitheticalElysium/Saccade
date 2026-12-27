"""Rebuild the offline wall-clock worksheet from the experiment ledger."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
ledger = json.loads((ROOT / "camera_cost.json").read_text())
base = ledger["forecasts"]["other"]
costs = ledger["charges"]


def option(key, title):
    data = ledger["forecasts"][key]

    def rate(label):
        parts = data["parts"][label]
        return parts["subtotal"] / parts["updates"]

    return dict(key=key, title=title, short=rate("short"), long=rate("long"))


presets = [option("screen", "First sample"), option("other", "Second sample")]
if "wide" in ledger["forecasts"]:
    presets.append(option("wide", "Reset cycle"))
margin = ROOT / "margin_cost.json"
if margin.is_file():
    ledger["forecasts"]["economy"] = json.loads(margin.read_text())["projections"]
    presets.append(option("economy", "Long-step cache"))
actual = ROOT.parent / "20261228_ap16_candidate/priced.json"
default = presets[-1]["key"]
if actual.is_file():
    test = json.loads(actual.read_text())
    table = test["schedule"]
    presets.append(
        dict(key="instrument", title="Final sensor", short=table["short"]["mean"], long=table["long"]["mean"])
    )
    if test["hours"] > test["prior"]:
        default = "instrument"
inputs = dict(
    plan=default,
    presets=presets,
    early=sum(base["parts"][k]["subtotal"] for k in ["start", "learn", "middle"]),
    checks=base["extra_seconds"],
    calibration=costs["one_calibration"],
    short=base["parts"]["short"]["updates"],
    long=base["parts"]["long"]["updates"],
    budget=46800,
)
html = """<!doctype html>
<html lang="en"><head><meta name="viewport" content="width=device-width, initial-scale=1">
<meta charset="utf-8"><title>Memory Maze · AP1.6 time budget</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f7f8;color:#112e43;font-family:system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1030px;margin:auto;padding:clamp(1rem,5vw,3.4rem)}
header{display:flex;align-items:center;gap:1.1rem;color:#006f62;font-weight:730;font-size:.76rem;letter-spacing:.12em;text-transform:uppercase}
header span:first-child{padding-right:1.1rem;border-right:1px solid #9fb6be}
h1{font-size:clamp(2rem,5.5vw,3.2rem);letter-spacing:-.045em;line-height:1.15;margin:1.6rem 0 .8rem}
p{color:#405e70;line-height:1.55;max-width:76ch;margin:.6em 0 1.6em}h2{font-size:1.05rem;margin:0}
section{background:white;padding:clamp(1rem,3vw,1.7rem);border-radius:15px;border:1px solid #dae3e6}
.result{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:1rem}
#total{font-size:clamp(2rem,6vw,3.35rem);font-weight:710;letter-spacing:-.04em;line-height:1.3;display:block}
#margin{border-radius:7px;background:#dcf3e9;color:#006a55;font-weight:680;padding:.65rem 1rem}
#margin.over{color:#9e4024;background:#fbe5db}
.track{display:flex;align-items:stretch;position:relative;background:#e8eff3;height:18px;margin:2.75rem 0 1.35rem;border-radius:4px}
#tick{position:absolute;top:-6px;bottom:-6px;border-right:2px solid #18374d}
#tick span{position:absolute;white-space:nowrap;right:-8px;top:-23px;font-weight:650;font-size:.78rem}
.legend{display:grid;grid-template-columns:repeat(4,1fr);gap:.9rem;padding-bottom:1.2rem}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:.32rem}.legend b{display:block;margin-top:.3rem;font-size:1.13rem}
small,.legend,#desc,footer{font-size:.83rem;color:#426071}.legend b{color:#18374d}
#desc{border-top:1px solid #e0e8eb;padding-top:1rem;line-height:1.6}
.controls{margin-top:1rem}.choose{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:.9rem}
nav{display:flex;gap:.4rem;flex-wrap:wrap}button,input{font:inherit;color:inherit}button{padding:.55rem .72rem;border:1px solid #bdced3;background:white;border-radius:6px;font-weight:590;font-size:.83rem;cursor:pointer}
button:hover{border-color:#087567}button[aria-pressed=true]{background:#133d54;color:white;border-color:#133d54}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:1.7rem 3rem;margin-top:1.5rem}
label{font-size:.94rem;font-weight:600;display:block}
input[type=number]{display:block;margin-top:.6rem;max-width:100%;width:100%;border:1px solid #bbcfd4;border-radius:6px;padding:.6rem .7rem;background:#fbfcfd;font-weight:600}
input[type=range]{width:100%;margin:.8rem 0 0;accent-color:#007669}
output{float:right;color:#007669}
section p{margin:1rem 0 0;font-size:.84rem}footer{margin-top:1.5rem;line-height:1.6}
@media(max-width:620px){.legend{grid-template-columns:1fr 1fr}.grid{grid-template-columns:1fr;gap:1.25rem}
header{font-size:.64rem}#margin{font-size:.88rem}}
</style></head>
<body><main>
<header><span>Saccade</span><span>AP1.6 &nbsp; / &nbsp; Memory Maze</span></header>
<h1>Will training fit in 13 hours?</h1>
<p>Estimates include all 25.6 million observations, RGB depth, three memory queries in Mamba and eye training on the RTX 3060 Laptop GPU.</p>
<section><div class="result" aria-live="polite"><div><small>Projected training and checks</small><strong id="total"></strong></div><div id="margin"></div></div>
<div class="track" aria-hidden="true"><div id="tick"><span>13 h goal</span></div></div><div class="legend"></div><div id="desc"></div>
</section>
<section class="controls"><div class="choose"><h2>Test a timing scenario</h2><nav></nav></div>
<div class="grid">
<label>Active 64-step update · seconds<input id="short" type="number" inputmode="decimal" min=".1" max="60" step=".001"></label>
<label>Active 256-step update · seconds<input id="long" type="number" inputmode="decimal" min=".1" max="60" step=".001"></label>
<label>Calibration fits <output id="fitsText"></output><input type="range" id="fits" min="0" max="10" step="1" value="1"></label>
<label>Extra training time <output id="delayText"></output><input type="range" id="delay" min="0" max="15" step=".5" value="0"></label>
</div>
<p>Update times include routine memory collection. Enter observed averages including due eye lessons, excluding checkpoint tests. Extra time applies to all training stages. All scenarios share timings for the first 5,000 updates. Long-step cache reuses the Reset cycle episodes. Final sensor uses new walks and the corrected movement stream. The slower of those last two estimates is selected initially.</p>
</section>
<footer>Short measurements projected over a full schedule. Assumes a warm compiler cache and an 80% learned eye in service after the first release. Includes ten release checks, monitors and saves. Excludes separate scientific evaluation, interruptions, the additional signed travel experiment and AW1. Each fit is charged at the measured cost on 96 training mazes.</footer>
</main>
<script>
const data=@@INPUT@@;
const get=id=>document.getElementById(id);
const colors=['#7794ba','#345889','#037565','#cf9850'];
const groups=['First 5,000 updates','Active short','Active long','Checks and setup'];
let chosen;
const format=t=>{const minutes=Math.round(t/60);if(minutes<60)return minutes+" min";return Math.floor(minutes/60)+' h '+String(minutes%60).padStart(2,'0')+' min'};
function forecast(s,l,n,delay){
 const k=1+delay/100,parts=[k*data.early,k*data.short*s,k*data.long*l,data.checks+n*data.calibration];
 const total=parts.reduce((a,x)=>a+x,0);
 return {total,parts,headroom:data.budget-total,limit:(data.budget-parts[3]-parts[1]-parts[0])/(k*data.long)};
}
const buttons=data.presets.map(p=>{
 const b=document.createElement('button');b.type='button';b.textContent=p.title;b.onclick=()=>apply(p);
 document.querySelector("nav").append(b);return b;
});
const bars=groups.map((label,i)=>{
 const a=document.createElement("div");a.style.backgroundColor=colors[i];document.querySelector(".track").append(a);
 const row=document.createElement("div");row.innerHTML='<i style="background:'+colors[i]+'"></i>'+label+'<b></b>';
 document.querySelector(".legend").append(row);
 return [a,row.querySelector("b")];
});
function apply(p){
 chosen=p;for(const k of ['short','long'])get(k).value=String(p[k].toFixed(3));
 render();
}
function render(){
 const n=Number(get('fits').value),d=Number(get('delay').value);
 get('fitsText').textContent=n;get('delayText').textContent=d+'%';
 const s=chosen?chosen.short:Number(get('short').value),l=chosen?chosen.long:Number(get('long').value);
 buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(chosen===data.presets[i])));
 if(!(s>=.1&&l>=.1&&s<=60&&l<=60)){
  get('total').textContent='—';get('margin').textContent='Enter times between 0.1 and 60 seconds';get('desc').textContent='';
  bars.forEach(([a,b])=>{a.style.width='0';b.textContent='—'});return
 }
 const q=forecast(s,l,n,d),denom=Math.max(data.budget*1.08,q.total);
 get('total').textContent=format(q.total);
 get('margin').classList.toggle("over",q.headroom<0);
 get('margin').textContent=Math.abs(q.headroom)<60?'Under one minute '+(q.headroom<0?'over':'spare'):Math.round(Math.abs(q.headroom)/60)+' min '+(q.headroom<0?'over budget':'to spare');
 get('tick').style.left=(100*data.budget/denom)+'%';
 bars.forEach(([a,b],i)=>{a.style.width=100*q.parts[i]/denom+'%';b.textContent=format(q.parts[i]);});
 get('desc').textContent=q.limit>0?'To finish on time, keep the 256-step average at or below '+(Math.floor(q.limit*1000)/1000).toFixed(3)+' seconds before the extra slowdown. The schedule includes '+data.long.toLocaleString('en')+' long updates.':'The first stages and checks already use the entire budget.';
}
for(const k of ['short','long','fits','delay'])get(k).addEventListener('input',()=>{if(k==='short'||k==='long')chosen=null;render()});
apply(data.presets.find(p=>p.key===data.plan))
</script></body></html>"""
(ROOT / "clock.html").write_text(html.replace("@@INPUT@@", json.dumps(inputs, separators=(",", ":"))) + "\n")
