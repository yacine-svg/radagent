"""Animated 'agent flow' view: replays a finished run as messages travelling between the agents,
their MCP servers and the LLM. Pure Python (no Streamlit import) so it is unit-tested.

flow_data(final)  -> the facts the animation needs, all taken from the FinalState of the run
flow_html(data)   -> one self-contained HTML page (SVG + a little JavaScript), shown with
                     streamlit.components.v1.html
"""
from __future__ import annotations

import json


def _event(final: dict, node: str) -> dict:
    return next((e for e in final.get("trace", []) if e["node"] == node), {})


def _judge_note(message: str) -> dict:
    """The Gemini judge's note, from the explainer trace line (agents/explainer.py appends it after '; ')."""
    note = next((part.strip() for part in message.split("; ") if "Gemini judge" in part), "")
    return {"ran": bool(note) and "unavailable" not in note, "note": note}


def flow_data(final: dict, names: dict | None = None) -> dict:
    names = names or {}
    img, txt = final["image_result"], final["text_result"]
    fused = (final.get("fused") or {}).get("findings", [])
    by_class = final["knowledge"].get("by_class", {})
    patient = final.get("patient")
    reasons = final.get("reasons", [])
    top = max(img.get("findings", []), key=lambda f: f["prob"], default=None)
    explainer = _event(final, "explainer")
    return {
        "events": {e["node"]: {"message": e["message"], "ms": e["duration_ms"], "tool": e.get("tool")}
                   for e in final.get("trace", [])},
        "image": {"ok": img.get("error") is None, "n": len(img.get("findings", [])),
                  "maps": len(img.get("heatmaps", {})),
                  "top": f"{names.get(top['label'], top['label'])} {top['prob']:.2f}" if top else ""},
        "text": {"has_text": bool(txt.get("analyzed_text")), "ok": txt.get("error") is None,
                 "entities": len(txt.get("entities", [])),
                 "negated": sum(e["negated"] for e in txt.get("entities", [])),
                 "patient": patient["patient_id"] if patient else None,
                 "patient_found": bool(patient and patient.get("found"))},
        "knowledge": {"ok": final["knowledge"].get("error") is None, "classes": len(by_class),
                      "refs": sum(len(k["refs"]) for k in by_class.values())},
        "fusion": {"beta": (final.get("fused") or {}).get("beta"),
                   "conflicts": sum(1 for f in fused if f["conflict"])},
        "critic": {"decision": final["decision"],
                   "blocking": [r["code"] for r in reasons if r["severity"] == "abstain"],
                   "warnings": [r["code"] for r in reasons if r["severity"] == "warning"]},
        "explainer": {"llm": explainer.get("tool") == "groq", "cited": len(final.get("citations", []))},
        "judge": _judge_note(explainer.get("message", "")),
        "positives": [names.get(f["label"], f["label"]) for f in fused if f["above_threshold"]],
    }


# ------------------------------------------------------------------ the page
_PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
:root{--ink:#0F172A;--muted:#64748B;--line:#CBD5E1;--blue:#0B5CAD;--ok:#047857;--warn:#B45309;--stop:#B91C1C;}
*{box-sizing:border-box} body{margin:0;font-family:"Source Sans Pro",system-ui,-apple-system,Segoe UI,sans-serif;color:var(--ink);background:transparent}
.wrap{background:#fff;border:1px solid #E2E8F0;border-radius:14px;padding:12px 14px 6px}
.bar{display:flex;align-items:center;gap:10px;min-height:44px}
.tick{flex:1;font-size:14.5px;line-height:1.35;padding:8px 12px;border-radius:10px;background:#F1F5F9;transition:background .3s}
.tick b{color:var(--blue)} .tick.ok{background:#ECFDF5} .tick.warn{background:#FFFBEB} .tick.stop{background:#FEF2F2}
.tick.ok b{color:var(--ok)} .tick.warn b{color:var(--warn)} .tick.stop b{color:var(--stop)}
button{font:inherit;font-size:13px;border:1px solid #CBD5E1;background:#fff;border-radius:8px;padding:6px 11px;cursor:pointer}
button:hover{border-color:var(--blue);color:var(--blue)}
svg{width:100%;height:auto;display:block}
.edge{fill:none;stroke:var(--line);stroke-width:2}
.edge.mcp{stroke-dasharray:5 4}
.edge.hot{stroke:var(--blue);stroke-width:3}
.node rect{fill:#fff;stroke:#CBD5E1;stroke-width:1.6;transition:all .25s}
.node .ic{font-size:19px} .node .t{font-size:14px;font-weight:700;fill:var(--ink)} .node .s{font-size:11px;fill:var(--muted)}
.node .badge{font-size:11.5px;font-weight:600;fill:var(--muted)}
.node.active rect{stroke:var(--blue);stroke-width:2.6;fill:#EFF6FF;filter:drop-shadow(0 0 6px rgba(11,92,173,.45))}
.node.done rect{stroke:var(--ok);fill:#F0FDF4} .node.done .badge{fill:var(--ok)}
.node.warn rect{stroke:var(--warn);fill:#FFFBEB} .node.warn .badge{fill:var(--warn)}
.node.stop rect{stroke:var(--stop);fill:#FEF2F2} .node.stop .badge{fill:var(--stop)}
.node.skip{opacity:.38} .node.skip rect{stroke-dasharray:4 3}
.chip rect{fill:#F8FAFC;stroke:#94A3B8;stroke-dasharray:4 3}
.chip.active rect{fill:#EFF6FF;stroke:var(--blue);stroke-dasharray:none;filter:drop-shadow(0 0 5px rgba(11,92,173,.4))}
.chip.done rect{stroke:var(--ok);stroke-dasharray:none} .chip.skip{opacity:.35}
.chip text{font-size:12px;font-weight:600;fill:#334155;font-family:ui-monospace,Menlo,Consolas,monospace}
.lane{fill:#F8FAFC;stroke:#E2E8F0;stroke-dasharray:6 5}
.lanet{font-size:11px;fill:#94A3B8;font-weight:700;letter-spacing:.06em}
.pk rect{rx:9;ry:9} .pk text{font-size:11.5px;font-weight:700;fill:#fff}
.legend{display:flex;gap:18px;color:var(--muted);font-size:12px;padding:2px 4px 4px}
</style></head><body><div class="wrap">
<div class="bar"><div class="tick" id="tick">Press <b>Replay</b> to watch the agents work.</div>
<button id="replay">↻ Replay</button><button id="speed">Speed 1×</button></div>
<svg viewBox="0 0 1080 520" id="svg">
 <rect class="lane" x="508" y="58" width="164" height="388" rx="12"/><text class="lanet" x="590" y="78" text-anchor="middle">MCP SERVERS</text>
 <path class="edge" id="e-case-router" d="M127,260 L160,260"/>
 <path class="edge" id="e-router-image" d="M270,260 C292,260 293,120 307,120"/>
 <path class="edge" id="e-router-text" d="M270,260 L307,260"/>
 <path class="edge" id="e-router-knowledge" d="M270,260 C292,260 293,400 307,400"/>
 <path class="edge mcp" id="e-image-mcp" d="M473,104 L515,104"/>
 <path class="edge mcp" id="e-text-mcp" d="M473,244 L515,244"/>
 <path class="edge mcp" id="e-knowledge-mcp" d="M473,384 L515,384"/>
 <path class="edge" id="e-image-fusion" d="M473,136 L680,136 C700,136 695,260 715,260"/>
 <path class="edge" id="e-text-fusion" d="M473,276 L680,276 C700,276 695,260 715,260"/>
 <path class="edge" id="e-knowledge-fusion" d="M473,416 L680,416 C700,416 695,260 715,260"/>
 <path class="edge" id="e-fusion-critic" d="M825,260 L850,260"/>
 <path class="edge" id="e-critic-explainer" d="M910,288 L910,372"/>
 <path class="edge" id="e-critic-abstain" d="M910,232 L910,148"/>
 <path class="edge" id="e-abstain-explainer" d="M970,120 C1048,120 1048,400 970,400"/>
 <path class="edge mcp" id="e-explainer-llm" d="M890,428 L850,455"/>
 <path class="edge mcp" id="e-explainer-judge" d="M930,428 L975,455"/>
 <g id="nodes"></g><g id="packets"></g>
</svg>
<div class="legend"><span>▢ agent (LangGraph node)</span><span>┅ MCP tool call</span><span>● message between agents</span></div>
</div>
<script>
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const NODES = {
  case:{x:72,y:260,w:110,ic:"🗂️",t:"Case",s:"X-ray + text"},
  router:{x:215,y:260,w:110,ic:"🧭",t:"Router",s:"checks inputs"},
  image:{x:390,y:120,w:166,ic:"🩻",t:"Image agent",s:"DenseNet-121"},
  text:{x:390,y:260,w:166,ic:"📝",t:"Text agent",s:"clinical text + history"},
  knowledge:{x:390,y:400,w:166,ic:"📚",t:"Knowledge agent",s:"ICD-10 · notes · PubMed"},
  fusion:{x:770,y:260,w:110,ic:"🔀",t:"Fusion",s:"log-odds"},
  critic:{x:910,y:260,w:120,ic:"🛡️",t:"Critic",s:"may abstain"},
  abstain:{x:910,y:120,w:120,ic:"✋",t:"Abstain",s:"refer to clinician"},
  explainer:{x:910,y:400,w:120,ic:"🧾",t:"Explainer",s:"grounded report"},
};
const CHIPS = {
  "image-mcp":{x:590,y:104,t:"vision-server"}, "text-mcp":{x:590,y:244,t:"patient-server"},
  "knowledge-mcp":{x:590,y:384,t:"knowledge-server"}, "llm":{x:836,y:470,t:"Groq LLM"}, "judge":{x:990,y:470,t:"Gemini judge"},
};
function el(tag, attrs, parent){ const e=document.createElementNS(NS,tag); for(const k in attrs) e.setAttribute(k,attrs[k]); if(parent) parent.appendChild(e); return e; }
function txt(parent, x, y, cls, s, anchor){ const t=el("text",{x,y,class:cls,"text-anchor":anchor||"middle"},parent); t.textContent=s; return t; }
const layer = document.getElementById("nodes"), pk = document.getElementById("packets");
for (const [id,n] of Object.entries(NODES)){
  const g = el("g",{id:"n-"+id,class:"node",transform:`translate(${n.x},${n.y})`},layer);
  el("rect",{x:-n.w/2,y:-28,width:n.w,height:56,rx:12},g);
  txt(g,-n.w/2+18,-2,"ic",n.ic); txt(g,-n.w/2+34,-4,"t",n.t,"start"); txt(g,-n.w/2+34,13,"s",n.s,"start");
  txt(g,0,44,"badge","").setAttribute("id","b-"+id);
}
for (const [id,c] of Object.entries(CHIPS)){
  const g = el("g",{id:"c-"+id,class:"chip",transform:`translate(${c.x},${c.y})`},layer);
  el("rect",{x:-74,y:-15,width:148,height:30,rx:8},g); txt(g,0,4,"",c.t);
}
let speed = 1, run = 0;
const wait = ms => new Promise(r => setTimeout(r, ms/speed));
const node = (id, st) => document.getElementById("n-"+id).setAttribute("class","node "+(st||""));
const chip = (id, st) => document.getElementById("c-"+id).setAttribute("class","chip "+(st||""));
const badge = (id, s) => { document.getElementById("b-"+id).textContent = s; };
function tick(html, tone){ const t=document.getElementById("tick"); t.className="tick "+(tone||""); t.innerHTML=html; }
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const ev = n => (D.events[n] || {});
function packet(edge, label, color, ms, back){
  return new Promise(res => {
    const p = document.getElementById("e-"+edge); p.classList.add("hot");
    const L = p.getTotalLength(), w = Math.max(28, label.length*6.6+16);
    const g = el("g",{class:"pk"},pk);
    el("rect",{x:-w/2,y:-10,width:w,height:20,fill:color||"#0B5CAD"},g); txt(g,0,4,"",label);
    const t0 = performance.now(), dur = ms/speed;
    (function step(now){
      let k = Math.min(1,(now-t0)/dur); const e = k<.5 ? 2*k*k : 1-Math.pow(-2*k+2,2)/2;
      const pt = p.getPointAtLength((back ? 1-e : e)*L); g.setAttribute("transform",`translate(${pt.x},${pt.y})`);
      if (k<1) requestAnimationFrame(step); else { g.remove(); p.classList.remove("hot"); res(); }
    })(t0);
  });
}
function reset(){
  pk.innerHTML = "";
  for (const id in NODES){ node(id,""); badge(id,""); }
  for (const id in CHIPS) chip(id,"");
  document.querySelectorAll(".edge").forEach(e => e.classList.remove("hot"));
}
async function play(){
  const me = ++run, alive = () => me === run;
  reset();
  const BLUE="#0B5CAD", GREEN="#047857", AMBER="#B45309", RED="#B91C1C", GREY="#64748B";
  // 1. case -> router
  node("case","active"); tick("<b>New case</b> — an X-ray"+(D.text.has_text?", a clinical text":"")+(D.text.patient?" and patient "+esc(D.text.patient):"")+" arrive.");
  await wait(700); if(!alive()) return;
  await packet("case-router","case",BLUE,800); if(!alive()) return;
  node("case","done"); node("router","active"); tick("<b>Router</b> — "+esc(ev("router").message)); await wait(900); if(!alive()) return;
  node("router","done"); badge("router","3 agents in parallel");
  // 2. fan-out
  tick("<b>Fan-out</b> — LangGraph starts the image, text and knowledge agents <b>at the same time</b>.");
  await Promise.all([packet("router-image","X-ray",BLUE,900), packet("router-text",D.text.has_text?"text":"no text",D.text.has_text?BLUE:GREY,900),
                     packet("router-knowledge","4 classes",BLUE,900)]); if(!alive()) return;
  ["image","text","knowledge"].forEach(n => node(n,"active"));
  // 3. MCP calls in parallel
  tick("<b>MCP tool calls</b> — each agent asks its server: <code>classify_image</code>"+(D.text.patient?", <code>get_patient_history</code>":"")+", <code>icd10_lookup</code> · <code>search_pubmed</code> · <code>guideline_snippets</code>.");
  const imageCall = (async () => {
    chip("image-mcp","active"); await packet("image-mcp","classify_image",BLUE,750); if(!alive()) return;
    await packet("image-mcp", D.image.ok ? D.image.n+" probs" : "error", D.image.ok?GREEN:RED, 750, true); if(!alive()) return;
    if (D.image.maps){ await packet("image-mcp","gradcam",BLUE,600); if(!alive()) return; await packet("image-mcp",D.image.maps+" map"+(D.image.maps>1?"s":""),GREEN,600,true); }
    chip("image-mcp", D.image.ok?"done":""); node("image", D.image.ok?"done":"stop"); badge("image", D.image.ok ? "top: "+D.image.top : "image failed");
  })();
  const textCall = (async () => {
    if (D.text.patient){ chip("text-mcp","active"); await packet("text-mcp","get_patient_history",BLUE,750); if(!alive()) return;
      await packet("text-mcp", D.text.patient_found?"history":"not found", D.text.patient_found?GREEN:AMBER, 750, true); chip("text-mcp","done"); }
    else { chip("text-mcp","skip"); await wait(900); }
    if(!alive()) return;
    node("text", D.text.ok ? "done" : "warn");
    badge("text", !D.text.has_text ? "no text" : D.text.entities+" entities · "+D.text.negated+" negated");
  })();
  const knowCall = (async () => {
    chip("knowledge-mcp","active"); await packet("knowledge-mcp","icd10 · pubmed · notes",BLUE,850); if(!alive()) return;
    await packet("knowledge-mcp", D.knowledge.refs+" refs", D.knowledge.ok?GREEN:AMBER, 850, true);
    chip("knowledge-mcp","done"); node("knowledge", D.knowledge.ok?"done":"warn"); badge("knowledge", D.knowledge.refs+" refs · "+D.knowledge.classes+" classes");
  })();
  await Promise.all([imageCall, textCall, knowCall]); if(!alive()) return;
  tick("<b>Agents done</b> — image: "+esc(ev("image_agent").message)+" · text: "+esc(ev("text_agent").message));
  await wait(1100); if(!alive()) return;
  // 4. join at fusion
  tick("<b>Join</b> — fusion waits for all three agents, then combines image and text.");
  await Promise.all([packet("image-fusion","p_image",BLUE,1000), packet("text-fusion","signals",BLUE,1000), packet("knowledge-fusion","evidence",BLUE,1000)]); if(!alive()) return;
  node("fusion","active"); tick("<b>Fusion</b> — p = σ(logit(p_image) + β·s) · "+esc(ev("fusion").message)); await wait(1100); if(!alive()) return;
  node("fusion", D.fusion.conflicts ? "warn" : "done"); badge("fusion","β="+D.fusion.beta+" · "+D.fusion.conflicts+" conflict"+(D.fusion.conflicts===1?"":"s"));
  // 5. critic
  await packet("fusion-critic","fused",D.fusion.conflicts?AMBER:BLUE,700); if(!alive()) return;
  node("critic","active"); tick("<b>Critic</b> — "+esc(ev("critic").message)); await wait(1100); if(!alive()) return;
  const abst = D.critic.decision === "abstain";
  node("critic", abst ? "stop" : (D.critic.warnings.length ? "warn" : "done"));
  badge("critic", abst ? "abstain: "+D.critic.blocking.join(", ") : "ok"+(D.critic.warnings.length?" · "+D.critic.warnings.join(", "):""));
  if (abst){
    await packet("critic-abstain","abstain",RED,700); if(!alive()) return;
    node("abstain","stop"); badge("abstain","no conclusion"); tick("<b>Abstain</b> — "+esc(ev("abstain").message), "stop"); await wait(1200); if(!alive()) return;
    await packet("abstain-explainer","explain why",RED,1000); if(!alive()) return;
  } else {
    node("abstain","skip");
    await packet("critic-explainer","ok",GREEN,700); if(!alive()) return;
  }
  // 6. explainer (+ LLM)
  node("explainer","active");
  if (D.explainer.llm){
    tick("<b>Explainer</b> — sends only the evidence to the LLM, then checks headings, PMIDs and the disclaimer.");
    chip("llm","active"); await packet("explainer-llm","evidence",BLUE,600); if(!alive()) return;
    await wait(500); if(!alive()) return; await packet("explainer-llm","draft",GREEN,600,true); if(!alive()) return; chip("llm","done");
    if (D.judge.ran){
      tick("<b>Gemini judge</b> — checks every sentence of the draft against the evidence.");
      chip("judge","active"); await packet("explainer-judge","draft",BLUE,600); if(!alive()) return;
      await wait(500); if(!alive()) return; await packet("explainer-judge","checked",GREEN,600,true); if(!alive()) return;
      chip("judge","done"); tick("<b>"+esc(D.judge.note)+"</b>"); await wait(1200); if(!alive()) return;
    } else { chip("judge","skip"); }
  } else { chip("llm","skip"); chip("judge","skip"); tick("<b>Explainer</b> — writes the report from the template (no LLM, so nothing for the Gemini judge to check)."); await wait(900); if(!alive()) return; }
  node("explainer","done"); badge("explainer",(D.explainer.llm?"LLM":"template")+" · "+D.explainer.cited+" ref"+(D.explainer.cited===1?"":"s")+" · grounded ✓");
  await wait(500); if(!alive()) return;
  const found = D.positives.length ? D.positives.join(", ") : "no finding above threshold";
  if (abst) tick("<b>Decision: no conclusion</b> — the evidence conflicts, so the case is referred to a radiologist.","stop");
  else if (D.critic.warnings.length) tick("<b>Decision: ok, with a warning</b> — probable: "+esc(found)+". Check the points of attention.","warn");
  else tick("<b>Decision: ok</b> — probable: "+esc(found)+".","ok");
}
document.getElementById("replay").onclick = play;
document.getElementById("speed").onclick = e => { speed = speed===1 ? 2 : 1; e.target.textContent = "Speed "+speed+"×"; };
play();
</script></body></html>"""


def flow_html(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=True).replace("</", "<\\/")
    return _PAGE.replace("__DATA__", payload)
