#!/usr/bin/env python
"""Write a self-contained HTML report of the 2^5 knob study from compare_designs.py's JSON.

    python make_report.py [--in matrix32_compare.json] [--out matrix32_report.html]

The page embeds the designs, coordinates, pairwise overlaps, per-knob effects and the
cross-evaluation, and draws: the effect of each knob, a two-design comparison map, small
multiples of all 32 designs, and the cross-evaluation heat map.  No external resources.

The page script was reviewed by hand but not run in a browser on Perlmutter (no JavaScript engine
there); open the page once after changing it.
"""
import argparse, json, os
import numpy as np
import lagr_common as lc

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", default=lc.OUT + "/matrix32_compare.json")
ap.add_argument("--out", default=lc.OUT + "/matrix32_report.html")
ap.add_argument("--qoi-coords", default="/global/homes/s/srvenkat/mesh_generation/mw-mesh-300m-qoi-21-latlon.csv")
args = ap.parse_args()

z = json.load(open(args.inp))
qoi = np.loadtxt(args.qoi_coords, delimiter=",", skiprows=1)[:, :2].tolist() if os.path.exists(args.qoi_coords) else []
data = {
    "configs": [{k: c[k] for k in ("criterion", "goal", "pressure", "window", "velocity", "tag", "name", "n", "sensors")}
                for c in z["configs"]],
    "coords": [[round(a, 4), round(b, 4)] for a, b in z["coords_lonlat"]],
    "qoi": [[round(a, 4), round(b, 4)] for a, b in qoi],
    "sizes": z["sizes"],
    "pairs": z["pairs"],
    "knobs": {k: {kn: {q: e[q] for q in ("n_pairs", "shared_mean", "jaccard_mean", "jaccard_min", "jaccard_max", "dist_km_mean")}
                  | {"shared_min": min(p["shared"] for p in e["pairs"]), "shared_max": max(p["shared"] for p in e["pairs"])}
                  for kn, e in d.items()} for k, d in z["knobs"].items()},
    "random": z["random_baseline"],
    "eff": z.get("efficiency", {}),
    "xeval": z.get("xeval", {}),
}

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>OED knob study</title>
<style>
:root{color-scheme:light;--surface:#fcfcfb;--surface-2:#f3f2ef;--border:#dddcd6;--text:#0b0b0b;--text-2:#52514e;--text-3:#8a8983;
--s1:#2a78d6;--s2:#eb6834;--both:#3d3c39;--cand:#c9c8c1;--qoi:#8a8983;
--q0:#eef4fd;--q1:#cde2fb;--q2:#9ec5f4;--q3:#6da7ec;--q4:#3987e5;--q5:#256abf;--q6:#184f95;--q7:#0d366b;--nodata:#ecebe7}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--surface:#1a1a19;--surface-2:#242422;--border:#3a3a37;--text:#f0efec;--text-2:#c3c2b7;--text-3:#8f8e86;
--s1:#3987e5;--s2:#d95926;--both:#d8d7cf;--cand:#4a4a46;--qoi:#8f8e86;
--q0:#1f2a3a;--q1:#0d366b;--q2:#184f95;--q3:#256abf;--q4:#3987e5;--q5:#6da7ec;--q6:#9ec5f4;--q7:#cde2fb;--nodata:#2a2a28}}
:root[data-theme="dark"]{color-scheme:dark;--surface:#1a1a19;--surface-2:#242422;--border:#3a3a37;--text:#f0efec;--text-2:#c3c2b7;--text-3:#8f8e86;
--s1:#3987e5;--s2:#d95926;--both:#d8d7cf;--cand:#4a4a46;--qoi:#8f8e86;
--q0:#1f2a3a;--q1:#0d366b;--q2:#184f95;--q3:#256abf;--q4:#3987e5;--q5:#6da7ec;--q6:#9ec5f4;--q7:#cde2fb;--nodata:#2a2a28}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--text);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:26px;line-height:1.2;margin:0 0 6px}
h2{font-size:19px;margin:40px 0 4px}
p{margin:6px 0 12px;max-width:78ch}
.sub{color:var(--text-2)}
.note{color:var(--text-2);font-size:13px}
.bar{position:sticky;top:0;z-index:5;background:var(--surface);padding:10px 0;border-bottom:1px solid var(--border);display:flex;gap:16px;align-items:center;flex-wrap:wrap}
.seg{display:inline-flex;border:1px solid var(--border);border-radius:8px;overflow:hidden}
.seg button{border:0;background:transparent;color:var(--text-2);padding:6px 12px;font:inherit;cursor:pointer}
.seg button[aria-pressed="true"]{background:var(--text);color:var(--surface)}
.seg button:focus-visible{outline:2px solid var(--s1);outline-offset:-2px}
.lbl{font-size:13px;color:var(--text-2)}
.card{border:1px solid var(--border);border-radius:10px;padding:16px;background:var(--surface)}
.krow{display:grid;grid-template-columns:170px 1fr 150px;gap:12px;align-items:center;padding:7px 0}
.krow .name{font-weight:600}
.krow .name small{display:block;font-weight:400;color:var(--text-2)}
.track{position:relative;height:22px}
.track .fill{position:absolute;left:0;top:7px;height:8px;background:var(--s1);border-radius:0 4px 4px 0}
.track .rng{position:absolute;top:10px;height:2px;background:var(--text-3)}
.track .rnd{position:absolute;top:1px;width:2px;height:20px;background:var(--text-2)}
.track .axis{position:absolute;left:0;right:0;top:10.5px;height:1px;background:var(--border)}
.krow .val{font-variant-numeric:tabular-nums}
.krow .val b{font-size:17px}
.axisrow{display:grid;grid-template-columns:170px 1fr 150px;gap:12px;color:var(--text-3);font-size:12px}
.axisrow div:nth-child(2){display:flex;justify-content:space-between}
.cmp{display:grid;grid-template-columns:minmax(220px,300px) 1fr;gap:24px;align-items:start}
@media (max-width:760px){.cmp{grid-template-columns:1fr}.krow,.axisrow{grid-template-columns:110px 1fr 110px}}
.pick{display:grid;grid-template-columns:auto 1fr;gap:6px 10px;align-items:center;margin:0 0 14px}
.pick .who{font-weight:600;display:flex;align-items:center;gap:6px}
.sw{display:inline-block;width:12px;height:12px;border-radius:50%}
.stat{display:flex;gap:28px;flex-wrap:wrap;margin:8px 0 14px}
.stat div b{display:block;font-size:24px;line-height:1.1;font-variant-numeric:tabular-nums}
.stat div span{color:var(--text-2);font-size:13px}
table{border-collapse:collapse;font-size:13px}
th,td{padding:4px 10px;border-bottom:1px solid var(--border);text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
th{color:var(--text-2);font-weight:600}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--text-2);margin:6px 0}
.legend span{display:inline-flex;align-items:center;gap:6px}
.grid{display:grid;grid-template-columns:86px repeat(8,minmax(0,1fr));gap:6px;align-items:start}
.grid .ch{font-size:11px;color:var(--text-2);text-align:center;line-height:1.25}
.grid .rh{font-size:12px;color:var(--text-2);padding-top:30px}
.mini{border:1px solid var(--border);border-radius:6px;cursor:pointer;background:var(--surface);padding:0;display:block;width:100%}
.mini:hover,.mini:focus-visible{border-color:var(--text-2);outline:none}
.mini.selA{border-color:var(--s1);box-shadow:0 0 0 1px var(--s1)}
.mini.selB{border-color:var(--s2);box-shadow:0 0 0 1px var(--s2)}
.scroll{overflow-x:auto}
.heat{border-collapse:separate;border-spacing:1px;font-size:10px}
.heat th{border:0;padding:0 3px;color:var(--text-2);font-weight:400;white-space:nowrap}
.heat th.col{height:118px;vertical-align:bottom;text-align:left}
.heat th.col div{writing-mode:vertical-rl;transform:rotate(180deg);white-space:nowrap}
.heat td{width:17px;height:17px;padding:0;border:0}
.heat td.own{outline:1.5px solid var(--text);outline-offset:-1.5px}
.ramp{display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--text-2)}
.ramp i{display:inline-block;width:22px;height:12px}
#tip{position:fixed;pointer-events:none;z-index:20;background:var(--text);color:var(--surface);padding:6px 9px;border-radius:6px;font-size:12px;line-height:1.35;max-width:300px;display:none;white-space:pre-line}
details{margin-top:10px}
summary{cursor:pointer;color:var(--text-2);font-size:13px}
select{font:inherit;color:var(--text);background:var(--surface);border:1px solid var(--border);border-radius:6px;padding:4px 6px;max-width:100%}
</style></head><body><main>
<h1>How each design knob moves the sensors</h1>
<p class="sub">Greedy selections from 600 candidate sites on the Cascadia margin, one per combination of five knobs:
A- or D-optimal, goal-oriented or standard, Eulerian or Lagrangian pressure, 420 s or 256 s observation window, pressure only or pressure plus velocity at every sensor. <span id="have"></span></p>
<div class="bar"><span class="lbl">Sensors in the design</span><div class="seg" id="ksel" role="group" aria-label="Design size"></div><span class="note" id="knote"></span></div>

<h2>Effect of each knob</h2>
<p>Each row compares pairs of designs that differ in that one knob and nothing else. The bar is the average number of sensors the two designs share; the thin line spans the smallest and largest pair. A short bar means the knob moves the design a lot. The vertical tick is what two random designs of the same size share.</p>
<div class="card"><div id="knobs"></div>
<div class="axisrow"><div></div><div><span>0</span><span id="axmax"></span></div><div></div></div>
<details><summary>Table</summary><div class="scroll"><table id="ktable"></table></div></details></div>

<h2>Compare two designs</h2>
<p>Pick any two of the 32. Sites chosen by both are dark; sites chosen by only one take that design's colour. Small grey dots are unselected candidates; hollow diamonds are the 21 forecast (QoI) locations.</p>
<div class="card cmp"><div><svg id="map" role="img" aria-label="Map of the two designs"></svg>
<div class="legend"><span><i class="sw" style="background:var(--both)"></i>both</span><span><i class="sw" style="background:var(--s1)"></i>only A</span><span><i class="sw" style="background:var(--s2)"></i>only B</span></div></div>
<div><div class="pick"><span class="who"><i class="sw" style="background:var(--s1)"></i>A</span><select id="selA" aria-label="Design A"></select>
<span class="who"><i class="sw" style="background:var(--s2)"></i>B</span><select id="selB" aria-label="Design B"></select></div>
<div class="stat" id="cmpstat"></div>
<p class="note" id="cmpnote"></p>
<div class="scroll"><table id="cmptable"></table></div>
<p class="note">"Own" is the design selected for exactly that setup and objective. 100% means the design does as well there as the one built for it.</p></div></div>

<h2>All 32 designs</h2>
<p>Columns are the observation setups, rows the objectives. Click a panel to make it design A above; shift-click for design B.</p>
<div class="scroll"><div class="grid" id="grid" style="min-width:860px"></div></div>

<h2>How a design performs on a different problem</h2>
<p>Each row is a design; each column is a setup and objective it is scored on. The cell is the design's score relative to the design selected for that column (outlined cells are a design on its own problem, 100% by definition). Columns are grouped by objective, because each objective has its own scale.</p>
<div class="ramp"><span>lower</span><i style="background:var(--q0)"></i><i style="background:var(--q1)"></i><i style="background:var(--q2)"></i><i style="background:var(--q3)"></i><i style="background:var(--q4)"></i><i style="background:var(--q5)"></i><i style="background:var(--q6)"></i><i style="background:var(--q7)"></i><span>100% of the column's own design</span><span id="rampnote"></span></div>
<div class="scroll" style="margin-top:8px"><table class="heat" id="heat"></table></div>
<p class="note">D scores are log-determinants, goal-oriented D is the log-determinant reduction of the QoI covariance, goal-oriented A is the QoI variance removed, and standard A is the parameter variance removed (trace of K⁻¹GG*). Scores come from the selection code in single precision with double-precision arithmetic where it matters; it agrees with an independent double-precision evaluation to about 1e-5.</p>
<div id="tip" role="status"></div>
</main>
<script>
const D = __DATA__;
const KN = ["goal","criterion","velocity","window","pressure"];
const KNAME = {goal:["Goal-oriented vs standard","targets the forecast, or the whole parameter field"],criterion:["A- vs D-optimal","trace or determinant"],
  velocity:["Velocity vs pressure only","a velocity channel at every sensor"],window:["256 s vs 420 s window","how long the sensors record"],pressure:["Lagrangian vs Eulerian","pressure observation type"]};
const OBJ = ["doptimal","qoi","aqoi","aoptimal"], OBJL = {doptimal:"D, standard",qoi:"D, goal-oriented",aqoi:"A, goal-oriented",aoptimal:"A, standard"};
const TAGS = [...new Set(D.configs.map(c=>c.tag))];
const tagL = t => { const m = t.match(/^(eul|lag)_nt(\d+)(_VP)?$/); return (m[1]=="eul"?"Eulerian":"Lagrangian")+" "+m[2]+" s"+(m[3]?" +v":""); };
const cfgL = c => OBJL[c.name.split("_")[0]] + " · " + tagL(c.tag);
const byName = Object.fromEntries(D.configs.map((c,i)=>[c.name,i]));
let K = String(D.sizes.includes(100)?100:D.sizes[0]), A = byName["qoi_eul_nt420"] ?? 0, B = byName["doptimal_eul_nt420"] ?? 1;
const $ = id => document.getElementById(id), el = (t,a={},txt) => { const e=document.createElement(t); for(const k in a) e.setAttribute(k,a[k]); if(txt!==undefined) e.textContent=txt; return e; };
const svg = (t,a={}) => { const e=document.createElementNS("http://www.w3.org/2000/svg",t); for(const k in a) e.setAttribute(k,a[k]); return e; };
const tip = $("tip");
function showTip(ev,text){ tip.textContent=text; tip.style.display="block"; const r=tip.getBoundingClientRect(); let x=ev.clientX+14,y=ev.clientY+14;
  if(x+r.width>innerWidth-8) x=ev.clientX-r.width-14; if(y+r.height>innerHeight-8) y=ev.clientY-r.height-14; tip.style.left=Math.max(4,x)+"px"; tip.style.top=Math.max(4,y)+"px"; }
function hideTip(){ tip.style.display="none"; }
function hover(node,textFn){ node.addEventListener("pointermove",ev=>showTip(ev,textFn())); node.addEventListener("pointerleave",hideTip);
  node.addEventListener("focus",()=>{const r=node.getBoundingClientRect(); showTip({clientX:r.right,clientY:r.top},textFn());}); node.addEventListener("blur",hideTip); }
// projection: equirectangular around the mean latitude
const lon=D.coords.map(p=>p[0]), lat=D.coords.map(p=>p[1]);
const lat0=lat.reduce((a,b)=>a+b,0)/lat.length, cx=Math.cos(lat0*Math.PI/180);
const xs=lon.map(v=>v*cx), x0=Math.min(...xs), x1=Math.max(...xs), y0=Math.min(...lat), y1=Math.max(...lat);
function proj(lo,la,w,h,pad){ const s=Math.min((w-2*pad)/(x1-x0),(h-2*pad)/(y1-y0)); const ox=(w-s*(x1-x0))/2, oy=(h-s*(y1-y0))/2; return [ox+(lo*cx-x0)*s, h-oy-(la-y0)*s]; }
const design = (i,k) => { const c=D.configs[i]; return c.sensors.length>=k ? c.sensors.slice(0,k) : null; };

function drawSizes(){ const g=$("ksel"); g.textContent=""; for(const k of D.sizes){ const b=el("button",{type:"button","aria-pressed":String(k)==K},String(k)); b.onclick=()=>{K=String(k); render();}; g.appendChild(b);} }

function drawKnobs(){
  const box=$("knobs"); box.textContent=""; const kk=+K, e=D.knobs[K]||{}, rnd=D.random[K];
  const rows=KN.filter(n=>e[n]).sort((a,b)=>e[a].shared_mean-e[b].shared_mean);
  for(const n of rows){ const d=e[n]; const row=el("div",{class:"krow",tabindex:"0"});
    const nm=el("div",{class:"name"},KNAME[n][0]); nm.appendChild(el("small",{},KNAME[n][1])); row.appendChild(nm);
    const tr=el("div",{class:"track"}); tr.appendChild(el("div",{class:"axis"}));
    const f=el("div",{class:"fill"}); f.style.width=(100*d.shared_mean/kk)+"%"; tr.appendChild(f);
    const r=el("div",{class:"rng"}); r.style.left=(100*d.shared_min/kk)+"%"; r.style.width=(100*(d.shared_max-d.shared_min)/kk)+"%"; tr.appendChild(r);
    const sharedRnd = rnd ? 2*kk*rnd.jaccard/(1+rnd.jaccard) : null;
    if(sharedRnd!==null){ const t=el("div",{class:"rnd"}); t.style.left=(100*sharedRnd/kk)+"%"; tr.appendChild(t); }
    row.appendChild(tr);
    const v=el("div",{class:"val"}); v.appendChild(el("b",{},d.shared_mean.toFixed(0))); v.appendChild(document.createTextNode(" of "+kk+" shared"));
    v.appendChild(el("div",{class:"note"},d.dist_km_mean.toFixed(1)+" km apart")); row.appendChild(v);
    hover(row,()=>KNAME[n][0]+"\n"+d.n_pairs+" pairs of designs\nshared sensors: mean "+d.shared_mean.toFixed(1)+", range "+d.shared_min+"–"+d.shared_max+" of "+kk+
      "\nmean nearest-neighbour distance "+d.dist_km_mean.toFixed(1)+" km"+(sharedRnd!==null?"\nrandom designs: "+sharedRnd.toFixed(1)+" shared, "+rnd.dist_km.toFixed(1)+" km":""));
    box.appendChild(row); }
  $("axmax").textContent=kk+" shared";
  const t=$("ktable"); t.textContent=""; const hd=el("tr"); ["Knob","Pairs","Shared (mean)","Shared (min–max)","Jaccard","Distance (km)"].forEach(h=>hd.appendChild(el("th",{},h))); t.appendChild(hd);
  for(const n of rows){ const d=e[n], r=el("tr"); [KNAME[n][0],d.n_pairs,d.shared_mean.toFixed(1),d.shared_min+"–"+d.shared_max,d.jaccard_mean.toFixed(3),d.dist_km_mean.toFixed(1)].forEach(x=>r.appendChild(el("td",{},String(x)))); t.appendChild(r); }
  if(rnd){ const r=el("tr"); ["Two random designs","",(2*kk*rnd.jaccard/(1+rnd.jaccard)).toFixed(1),"",rnd.jaccard.toFixed(3),rnd.dist_km.toFixed(1)].forEach(x=>r.appendChild(el("td",{},String(x)))); t.appendChild(r); }
  const missing=D.configs.filter(c=>c.sensors.length<kk).length; $("knote").textContent = missing ? missing+" of 32 designs have fewer than "+kk+" sensors and are left out at this size." : "";
}

function fillSelect(s,cur){ s.textContent=""; for(const o of OBJ){ const g=el("optgroup",{label:OBJL[o]}); D.configs.forEach((c,i)=>{ if(c.name.startsWith(o+"_")){ const op=el("option",{value:i},tagL(c.tag)+(c.sensors.length?"":" (not run)")); if(i==cur) op.selected=true; g.appendChild(op);} }); s.appendChild(g);} }
function pct(x){ return x==null ? "–" : (100*x).toFixed(1)+"%"; }
function eff(designName,tag,obj){ const e=((D.eff[tag]||{})[obj]||{})[designName]; return e ? e[K] : null; }

function drawCompare(){
  const kk=+K, sa=design(A,kk), sb=design(B,kk), m=$("map"); m.textContent="";
  const W=280,H=760; m.setAttribute("viewBox","0 0 "+W+" "+H); m.setAttribute("width","100%");
  const inA=new Set(sa||[]), inB=new Set(sb||[]);
  D.qoi.forEach(q=>{ const [x,y]=proj(q[0],q[1],W,H,14); const d=svg("path",{d:"M"+x+" "+(y-5)+"L"+(x+5)+" "+y+"L"+x+" "+(y+5)+"L"+(x-5)+" "+y+"Z",fill:"none",stroke:"var(--qoi)","stroke-width":"1.2"}); m.appendChild(d); });
  const order=[[],[],[],[]];
  D.coords.forEach((p,i)=>{ const a=inA.has(i), b=inB.has(i); order[a&&b?3:a?1:b?2:0].push(i); });
  const style=[["var(--cand)",1.6],["var(--s1)",4.2],["var(--s2)",4.2],["var(--both)",4.2]], lab=["not selected","only A","only B","both"];
  order.forEach((ids,g)=>ids.forEach(i=>{ const [x,y]=proj(lon[i],lat[i],W,H,14);
    const c=svg("circle",{cx:x.toFixed(1),cy:y.toFixed(1),r:style[g][1],fill:style[g][0]}); if(g) { c.setAttribute("stroke","var(--surface)"); c.setAttribute("stroke-width","1.2"); }
    m.appendChild(c);
    const hit=svg("circle",{cx:x.toFixed(1),cy:y.toFixed(1),r:6.5,fill:"transparent"});
    hover(hit,()=>"site "+i+" ("+lat[i].toFixed(2)+"°N, "+(-lon[i]).toFixed(2)+"°W)\n"+lab[g]+(inA.has(i)?"\nA: pick #"+(D.configs[A].sensors.indexOf(i)+1):"")+(inB.has(i)?"\nB: pick #"+(D.configs[B].sensors.indexOf(i)+1):"")); m.appendChild(hit); }));
  const st=$("cmpstat"); st.textContent="";
  const add=(v,l)=>{ const d=el("div"); d.appendChild(el("b",{},v)); d.appendChild(el("span",{},l)); st.appendChild(d); };
  if(sa&&sb){ const sh=order[3].length, P=D.pairs[K]; add(String(sh),"of "+kk+" sites shared"); add((P.jaccard[A][B]??0).toFixed(2),"Jaccard overlap"); add((P.dist_km[A][B]??0).toFixed(1)+" km","mean distance between the sets");
    $("cmpnote").textContent="Two random designs of this size share about "+(2*kk*D.random[K].jaccard/(1+D.random[K].jaccard)).toFixed(0)+" sites and sit "+D.random[K].dist_km.toFixed(0)+" km apart."; }
  else { add("–","one of the designs has fewer than "+kk+" sensors"); $("cmpnote").textContent=""; }
  const t=$("cmptable"); t.textContent=""; const ca=D.configs[A], cb=D.configs[B];
  const hd=el("tr"); ["Scored on","A","B"].forEach(h=>hd.appendChild(el("th",{},h))); t.appendChild(hd);
  const rowsSpec=[[ca,"A's own problem"],[cb,"B's own problem"]];
  for(const [c,lbl] of rowsSpec){ const o=c.name.split("_")[0]; const r=el("tr"); r.appendChild(el("td",{},lbl+": "+cfgL(c)));
    r.appendChild(el("td",{},pct(eff(ca.name,c.tag,o)))); r.appendChild(el("td",{},pct(eff(cb.name,c.tag,o)))); t.appendChild(r); }
}

function drawGrid(){
  const g=$("grid"); g.textContent=""; const kk=+K; g.appendChild(el("div"));
  TAGS.forEach(t=>g.appendChild(el("div",{class:"ch"},tagL(t))));
  for(const o of OBJ){ g.appendChild(el("div",{class:"rh"},OBJL[o]));
    for(const t of TAGS){ const i=byName[o+"_"+t]; const b=el("button",{class:"mini"+(i==A?" selA":i==B?" selB":""),type:"button","aria-label":cfgL(D.configs[i])});
      const W=90,H=250, s=svg("svg",{viewBox:"0 0 "+W+" "+H,width:"100%"}); const sel=design(i,kk), inS=new Set(sel||[]);
      D.coords.forEach((p,j)=>{ if(!inS.has(j)){ const [x,y]=proj(lon[j],lat[j],W,H,5); s.appendChild(svg("circle",{cx:x.toFixed(1),cy:y.toFixed(1),r:0.7,fill:"var(--cand)"})); }});
      (sel||[]).forEach(j=>{ const [x,y]=proj(lon[j],lat[j],W,H,5); s.appendChild(svg("circle",{cx:x.toFixed(1),cy:y.toFixed(1),r:1.9,fill:"var(--s1)"})); });
      if(!sel){ const tx=svg("text",{x:W/2,y:H/2,"text-anchor":"middle","font-size":"9",fill:"var(--text-3)"}); tx.textContent=D.configs[i].sensors.length?"< "+kk:"not run"; s.appendChild(tx); }
      b.appendChild(s); b.onclick=ev=>{ if(ev.shiftKey) B=i; else A=i; $("selA").value=A; $("selB").value=B; drawCompare(); drawGrid(); };
      hover(b,()=>cfgL(D.configs[i])+"\n"+D.configs[i].sensors.length+" sensors selected\nclick: design A · shift-click: design B"); g.appendChild(b); } }
}

function drawHeat(){
  const t=$("heat"); t.textContent=""; const cols=[]; for(const o of OBJ) for(const tg of TAGS) cols.push([tg,o]);
  let lo=1; for(const [tg,o] of cols){ const e=(D.eff[tg]||{})[o]||{}; for(const d in e){ const v=e[d][K]; if(v!=null&&v<lo) lo=v; } }
  lo=Math.max(0,Math.floor(lo*20)/20); const span=Math.max(1e-9,1-lo);
  $("rampnote").textContent=" · lightest = "+(100*lo).toFixed(0)+"% or less";
  const hr=el("tr"); hr.appendChild(el("th")); cols.forEach(([tg,o],ci)=>{ const th=el("th",{class:"col"}); th.appendChild(el("div",{},OBJL[o]+" · "+tagL(tg))); if(ci%TAGS.length==0&&ci) th.style.paddingLeft="7px"; hr.appendChild(th); }); t.appendChild(hr);
  D.configs.forEach((c,ri)=>{ const r=el("tr"); const th=el("th",{},cfgL(c)); th.style.textAlign="right"; if(ri%TAGS.length==0&&ri) th.style.paddingTop="7px"; r.appendChild(th);
    cols.forEach(([tg,o],ci)=>{ const v=eff(c.name,tg,o); const td=el("td",{tabindex:"0"}); const own=(c.name==o+"_"+tg);
      if(v==null) td.style.background="var(--nodata)"; else { const q=Math.min(7,Math.max(0,Math.round(7*(Math.min(v,1)-lo)/span))); td.style.background="var(--q"+q+")"; }
      if(own) td.className="own"; if(ci%TAGS.length==0&&ci) td.style.borderLeft="6px solid var(--surface)"; if(ri%TAGS.length==0&&ri) td.style.borderTop="6px solid var(--surface)";
      const raw=(((D.xeval[tg]||{})[o]||{})[c.name]||{})[K];
      hover(td,()=>"design: "+cfgL(c)+"\nscored on: "+OBJL[o]+" · "+tagL(tg)+"\n"+(v==null?"not evaluated at this size":pct(v)+" of that problem's own design")+(raw!=null?"\nscore "+Number(raw).toPrecision(6):""));
      r.appendChild(td); }); t.appendChild(r); });
}

function render(){ drawSizes(); drawKnobs(); drawCompare(); drawGrid(); drawHeat(); }
const done=D.configs.filter(c=>c.sensors.length).length; $("have").textContent = done+" of 32 selections are complete.";
fillSelect($("selA"),A); fillSelect($("selB"),B);
$("selA").onchange=e=>{A=+e.target.value; drawCompare(); drawGrid();}; $("selB").onchange=e=>{B=+e.target.value; drawCompare(); drawGrid();};
render();
</script></body></html>
"""

html = HTML.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
with open(args.out, "w") as f:
    f.write(html)
print("wrote", args.out, f"{len(html) / 1e6:.2f} MB")
