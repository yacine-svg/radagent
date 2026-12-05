"""Pure helpers for the Streamlit app (no Streamlit import, so they are unit-tested)."""
from __future__ import annotations

import html

ENTITY_COLORS = {"symptom": "#FEF3C7", "history": "#E0E7FF", "finding": "#FCE7F3"}
NODE_ICONS = {"router": "🧭", "image_agent": "🩻", "text_agent": "📝", "knowledge_agent": "📚",
              "fusion": "🔀", "critic": "🛡️", "abstain": "✋", "explainer": "🧾"}


def highlight_html(text: str, entities: list[dict]) -> str:
    """analyzed_text with every entity span highlighted by type; negated entities struck through."""
    out, pos = [], 0
    for e in sorted(entities, key=lambda e: e["span"][0]):
        s, t = e["span"]
        if s < pos:                                       # overlapping span: skip it
            continue
        out.append(html.escape(text[pos:s]))
        frag = html.escape(text[s:t])
        if e["negated"]:
            frag = f"<s>{frag}</s>"
        title = f"{e['type']}{' (negated)' if e['negated'] else ''}"
        out.append(f'<mark title="{title}" style="background:{ENTITY_COLORS.get(e["type"], "#EEE")};'
                   f'padding:0 3px;border-radius:4px">{frag}</mark>')
        pos = t
    out.append(html.escape(text[pos:]))
    return "".join(out).replace("\n", "<br>")


def finding_label(f: dict) -> str:
    """One line per fused finding for the progress bars."""
    text = {1: "text +", -1: "text −", 0: "text ·"}[f["s_text"]]
    marks = (" ✔" if f["above_threshold"] else "") + (" ⚠ conflict" if f["conflict"] else "")
    return (f"**{f['label']}** — combined {f['p_fused']:.2f} (image {f['p_image']:.2f}, {text}; "
            f"threshold {f['threshold']:.2f}){marks}")


def trace_line(event: dict) -> str:
    tool = f" · `{event['tool']}`" if event.get("tool") else ""
    return f"{NODE_ICONS.get(event['node'], '•')} **{event['node']}** — {event['message']} ({event['duration_ms']} ms){tool}"


def pubmed_url(pmid: str) -> str:
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"


def cited_refs(final: dict) -> list[dict]:
    """The references actually cited in the report, with the class they support."""
    out = []
    for label, k in final["knowledge"].get("by_class", {}).items():
        for r in k["refs"]:
            if r["pmid"] in final.get("citations", []) and r["pmid"] not in {x["pmid"] for x in out}:
                out.append(r | {"about": label, "url": pubmed_url(r["pmid"])})
    return out


def decision_banner(final: dict) -> tuple[str, str]:
    """(kind, message) — kind is 'success' or 'error' (Streamlit alert type)."""
    if final["decision"] == "abstain":
        return "error", "No conclusion: insufficient or contradictory evidence — referred for clinician review."
    positives = [f["label"] for f in (final.get("fused") or {}).get("findings", []) if f["above_threshold"]]
    return "success", ("Probable finding(s): " + ", ".join(positives)) if positives else "No finding above the decision thresholds."


def report_for_display(report_md: str) -> str:
    """Same report, smaller headings for the page (the stored report keeps the contract's '## ')."""
    return "\n".join("#### " + line[3:] if line.startswith("## ") else line for line in report_md.splitlines())


# ------------------------------------------------------------------ clinical light UI (v2)
CSS = """
<style>
:root { --ra-blue:#0B5CAD; --ra-ink:#0F172A; --ra-muted:#64748B; --ra-line:#E2E8F0;
        --ra-ok:#047857; --ra-warn:#B45309; --ra-stop:#B91C1C; --ra-soft:#F1F5F9; }
.block-container { padding-top: 3.6rem; max-width: 1320px; }
section[data-testid="stSidebar"] .stButton button, section[data-testid="stSidebar"] [data-testid="stButton"] button,
section[data-testid="stSidebar"] button[kind="primary"], section[data-testid="stSidebar"] [data-testid^="stBaseButton-primary"]
  { width: 100%; font-weight: 600; }
.ra-header { display:flex; align-items:center; justify-content:space-between; gap:16px; background:#fff;
             border:1px solid var(--ra-line); border-radius:14px; padding:14px 20px; margin-bottom:16px; }
.ra-brand { display:flex; align-items:center; gap:14px; }
.ra-logo { width:42px; height:42px; border-radius:11px; display:grid; place-items:center; font-size:22px;
           background:linear-gradient(135deg,#0B5CAD,#38BDF8); color:#fff; }
.ra-title { font-size:1.4rem; font-weight:700; color:var(--ra-ink); line-height:1.1; }
.ra-sub { color:var(--ra-muted); font-size:.86rem; margin-top:2px; }
.ra-pill { font-size:.76rem; padding:5px 11px; border-radius:999px; white-space:nowrap;
           background:#FEF3C7; color:#92400E; border:1px solid #FDE68A; }
.ra-card { background:#fff; border:1px solid var(--ra-line); border-radius:14px; padding:16px 18px; }
.ra-steps { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:8px 0 4px; }
.ra-step { background:#fff; border:1px solid var(--ra-line); border-radius:12px; padding:14px; }
.ra-step b { display:block; color:var(--ra-ink); margin:6px 0 4px; }
.ra-step span { color:var(--ra-muted); font-size:.85rem; }
.ra-cast { display:grid; grid-template-columns:1fr 1fr; gap:6px 14px; margin:6px 0 2px; font-size:.85rem; }
.ra-cast div { display:flex; align-items:baseline; gap:7px; color:var(--ra-muted); }
.ra-cast b { color:var(--ra-ink); font-weight:600; }
.ra-dot { width:11px; height:11px; border-radius:50%; flex:none; transform:translateY(1px); }
.ra-num { width:26px; height:26px; border-radius:50%; display:grid; place-items:center; font-size:.8rem;
          font-weight:700; background:#E0EDFB; color:var(--ra-blue); }
.ra-decision { background:#fff; border:1px solid var(--ra-line); border-left:6px solid; border-radius:12px;
               padding:14px 18px; margin:4px 0 14px; }
.ra-decision .t { font-size:1.08rem; font-weight:700; }
.ra-decision .m { color:#334155; margin-top:3px; }
.ra-decision.ok { border-left-color:var(--ra-ok); } .ra-decision.ok .t { color:var(--ra-ok); }
.ra-decision.warn { border-left-color:var(--ra-warn); } .ra-decision.warn .t { color:var(--ra-warn); }
.ra-decision.stop { border-left-color:var(--ra-stop); background:#FEF2F2; } .ra-decision.stop .t { color:var(--ra-stop); }
.ra-decision.neutral { border-left-color:var(--ra-blue); } .ra-decision.neutral .t { color:var(--ra-blue); }
.ra-reasons { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
.ra-chip { font-size:.76rem; padding:3px 9px; border-radius:999px; border:1px solid var(--ra-line);
           background:var(--ra-soft); color:#334155; white-space:nowrap; }
.ra-chip.stop { background:#FEE2E2; border-color:#FECACA; color:#991B1B; }
.ra-chip.warn { background:#FEF3C7; border-color:#FDE68A; color:#92400E; }
.ra-chip.ok { background:#D1FAE5; border-color:#A7F3D0; color:#065F46; }
.ra-chip.blue { background:#E0EDFB; border-color:#BFDBFE; color:#1E40AF; }
.ra-finding { background:#fff; border:1px solid var(--ra-line); border-radius:12px; padding:12px 14px; margin-bottom:10px; }
.ra-finding.pos { border-color:#93C5FD; box-shadow:0 0 0 1px #DBEAFE inset; }
.ra-finding.conflict { border-color:#FCD34D; }
.ra-fhead { display:flex; justify-content:space-between; align-items:baseline; gap:10px; }
.ra-fname { font-weight:650; color:var(--ra-ink); }
.ra-fval { font-size:1.35rem; font-weight:700; color:var(--ra-ink); font-variant-numeric:tabular-nums; }
.ra-bar { position:relative; height:9px; background:#EEF2F7; border-radius:6px; margin:8px 0 7px; }
.ra-bar .fill { position:absolute; left:0; top:0; bottom:0; border-radius:6px; }
.ra-bar .thr { position:absolute; top:-4px; width:2px; height:17px; background:#0F172A; border-radius:1px; }
.ra-fmeta { display:flex; flex-wrap:wrap; gap:6px; align-items:center; color:var(--ra-muted); font-size:.8rem; }
.ra-trace { list-style:none; padding:0; margin:0; }
.ra-trace li { display:grid; grid-template-columns:34px 1fr auto; gap:10px; align-items:start;
               padding:10px 0; border-bottom:1px solid var(--ra-line); }
.ra-trace li:last-child { border-bottom:none; }
.ra-trace .ic { width:30px; height:30px; border-radius:8px; background:var(--ra-soft); display:grid; place-items:center; }
.ra-trace .nd { font-weight:650; color:var(--ra-ink); }
.ra-trace .ms { color:#334155; font-size:.9rem; }
.ra-trace .du { color:var(--ra-muted); font-size:.8rem; font-variant-numeric:tabular-nums; }
.ra-trace code { font-size:.75rem; }
.ra-patient { color:#334155; font-size:.88rem; margin-top:8px; }
.ra-foot { color:var(--ra-muted); font-size:.8rem; text-align:center; margin-top:28px; }
mark { color:#0F172A; }
</style>
"""

SIGNAL = {1: ("text supports", "ok"), -1: ("text contradicts", "warn"), 0: ("not in text", "")}


def header_html(model: str, contract_version: str, disclaimer: str) -> str:
    return (f'<div class="ra-header"><div class="ra-brand"><div class="ra-logo">🩻</div><div>'
            f'<div class="ra-title">RadAgent</div>'
            f'<div class="ra-sub">Agentic decision support for chest X-rays · {html.escape(model)} · '
            f'contract v{html.escape(contract_version)}</div></div></div>'
            f'<div class="ra-pill">{html.escape(disclaimer)}</div></div>')


def steps_html() -> str:
    steps = [("Image model", "DenseNet-121 scores 4 conditions and shows where it looked (Grad-CAM)."),
             ("Clinical text", "The indication and the patient's history support or contradict each finding."),
             ("Evidence via MCP", "ICD-10 codes, guideline notes and PubMed references for every condition."),
             ("Fusion → critic → report", "Combined in log-odds; the critic may refuse to conclude.")]
    cards = "".join(f'<div class="ra-step"><div class="ra-num">{i}</div><b>{t}</b><span>{d}</span></div>'
                    for i, (t, d) in enumerate(steps, 1))
    return f'<div class="ra-steps">{cards}</div>'


# The robots in app/static/intro.mp4 and agents_cast.jpg (generated with Google Flow): who is who.
CAST = [("#8B5CF6", "Purple", "router"), ("#3B82F6", "Blue", "image agent"),
        ("#EC4899", "Pink", "text agent"), ("#14B8A6", "Teal", "knowledge agent"),
        ("#F97316", "Orange", "fusion"), ("#9CA3AF", "Grey", "critic"),
        ("#22C55E", "Green", "report writer"), ("#FDBA74", "Cottages", "the 3 MCP servers"),
        ("#E5E7EB", "Cloud", "the Groq LLM"), ("#FACC15", "Gold star", "the Gemini judge")]


def cast_html() -> str:
    rows = "".join(f'<div><span class="ra-dot" style="background:{c}"></span><b>{who}</b>{role}</div>'
                   for c, who, role in CAST)
    return f'<div class="ra-cast">{rows}</div>'


def decision_view(final: dict, names: dict | None = None) -> tuple[str, str, str]:
    """(tone, title, message) for the decision card. tone: ok | warn | stop | neutral."""
    names = names or {}
    reasons = final.get("reasons", [])
    if final["decision"] == "abstain":
        return "stop", "No conclusion — referred for clinician review", \
            "The evidence is insufficient or contradictory, so the system declines to conclude."
    positives = [names.get(f["label"], f["label"]) for f in (final.get("fused") or {}).get("findings", [])
                 if f["above_threshold"]]
    found = ", ".join(positives) if positives else "no finding above the decision thresholds"
    if any(r["severity"] == "warning" for r in reasons):
        return "warn", "Conclusion with a warning", f"Probable: {found}. Read the points of attention."
    if positives:
        return "ok", "Probable finding(s)", found
    return "neutral", "Nothing flagged", "No finding above the decision thresholds."


CHIP_FOR_SEVERITY = {"abstain": "stop", "warning": "warn", "info": ""}


def decision_html(final: dict, names: dict | None = None) -> str:
    tone, title, message = decision_view(final, names)
    chips = "".join(f'<span class="ra-chip {CHIP_FOR_SEVERITY.get(r["severity"], "")}">{html.escape(r["code"])}</span>'
                    for r in final.get("reasons", []))
    chips = f'<div class="ra-reasons">{chips}</div>' if chips else ""
    return (f'<div class="ra-decision {tone}"><div class="t">{html.escape(title)}</div>'
            f'<div class="m">{html.escape(message)}</div>{chips}</div>')


def finding_card_html(f: dict, name: str) -> str:
    """One condition: combined probability, bar with the threshold marker, image vs text."""
    p, thr = f["p_fused"], f["threshold"]
    color = "#B45309" if f["conflict"] else ("#0B5CAD" if f["above_threshold"] else "#94A3B8")
    cls = "conflict" if f["conflict"] else ("pos" if f["above_threshold"] else "")
    sig, sig_cls = SIGNAL[f["s_text"]]
    chips = [f'<span class="ra-chip">image {f["p_image"]:.2f}</span>', f'<span class="ra-chip {sig_cls}">{sig}</span>',
             f'<span>threshold {thr:.2f}</span>']
    if f["above_threshold"]:
        chips.append('<span class="ra-chip blue">above threshold</span>')
    if f["conflict"]:
        chips.append('<span class="ra-chip warn">⚠ conflict</span>')
    return (f'<div class="ra-finding {cls}"><div class="ra-fhead"><span class="ra-fname">{html.escape(name)}</span>'
            f'<span class="ra-fval">{p:.2f}</span></div>'
            f'<div class="ra-bar"><div class="fill" style="width:{p * 100:.1f}%;background:{color}"></div>'
            f'<div class="thr" style="left:calc({thr * 100:.1f}% - 1px)" title="threshold {thr:.2f}"></div></div>'
            f'<div class="ra-fmeta">{"".join(chips)}</div></div>')


def trace_html(events: list[dict]) -> str:
    rows = []
    for e in events:
        tool = f' · <code>{html.escape(e["tool"])}</code>' if e.get("tool") else ""
        rows.append(f'<li><div class="ic">{NODE_ICONS.get(e["node"], "•")}</div>'
                    f'<div><div class="nd">{html.escape(e["node"])}</div>'
                    f'<div class="ms">{html.escape(e["message"])}{tool}</div></div>'
                    f'<div class="du">{e["duration_ms"]} ms</div></li>')
    return f'<ul class="ra-trace">{"".join(rows)}</ul>'


def patient_html(p: dict | None) -> str:
    if not p:
        return ""
    if not p.get("found"):
        return f'<div class="ra-patient">Patient {html.escape(p["patient_id"])}: not found in the synthetic database.</div>'
    hist = "; ".join(p.get("history") or []) or "none"
    prior = "; ".join(p.get("prior_studies") or []) or "none"
    return (f'<div class="ra-patient"><b>Patient {html.escape(p["patient_id"])}</b> (synthetic) · {p["age"]} y, '
            f'{p["sex"]}, {"smoker" if p["smoker"] else "non-smoker"}<br>History: {html.escape(hist)}<br>'
            f'Prior studies: {html.escape(prior)}</div>')
