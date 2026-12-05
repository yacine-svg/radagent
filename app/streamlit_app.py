"""RadAgent — Streamlit app.  Run from the repo root:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                                    # all contract paths are relative to the repo root

import streamlit as st                            # noqa: E402
import streamlit.components.v1 as components      # noqa: E402

try:
    from dotenv import load_dotenv                # GROQ_API_KEY / GROQ_MODEL for the LLM explainer
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import agents.graph as G                          # noqa: E402
from app.agent_flow import flow_data, flow_html   # noqa: E402
from app.report_pdf import report_pdf         # noqa: E402
from app.render import (CSS, cast_html, decision_html, finding_card_html, header_html,  # noqa: E402
                        highlight_html, patient_html, pubmed_url, report_for_display, steps_html,
                        trace_html, trace_line)
from contracts import CONTRACT_VERSION, DISCLAIMER, FinalState  # noqa: E402
from servers.knowledge import clinical_name       # noqa: E402
from servers.patients import list_patient_ids    # noqa: E402

HAS_LANGGRAPH = importlib.util.find_spec("langgraph") is not None
IMAGE_IS_REAL = G.PARALLEL[0][1].__module__.endswith("real_agents")
DEMOS = {"— none —": None, "Agreement — cardiomegaly + CHF history": "agreement",
         "Conflict — warning (image 0.86, text says no)": "conflict",
         "Conflict — abstention (image 0.75, text says no)": "abstain"}
IMG_WIDTH = 470
INTRO_VIDEO = Path("app/static/intro.mp4")         # cartoon of the workflow (Google Flow)
CAST_IMAGE = Path("app/static/agents_cast.jpg")

st.set_page_config(page_title="RadAgent", page_icon="🩻", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(header_html("DenseNet-121 fine-tuned on Indiana" if IMAGE_IS_REAL else "demo image agent",
                        CONTRACT_VERSION, DISCLAIMER), unsafe_allow_html=True)


async def nih_second_opinion(image_path: str, case_id: str) -> dict:
    """Ahmed's NIH ResNet-18 through the vision-server (MCP), for the 'Second opinion' tab."""
    from mcp import Client
    from agents.mcp_client import target, tool_output
    try:
        async with Client(target("vision")) as c:
            pred = tool_output(await c.call_tool("classify_image_nih", {"image_path": image_path}))
            flagged = [f["label"] for f in pred["findings"] if f["above_threshold"]]
            labels = flagged or [max(pred["findings"], key=lambda f: f["prob"])["label"]]
            heatmaps = {}
            for label in labels:
                heatmaps[label] = tool_output(await c.call_tool(
                    "gradcam_nih", {"image_path": image_path, "label": label, "case_id": case_id}))
        return {"pred": pred, "heatmaps": heatmaps, "error": None}
    except Exception as e:                                         # noqa: BLE001 — shown in the tab
        return {"pred": None, "heatmaps": {}, "error": f"{type(e).__name__}: {e}"}


# ------------------------------------------------------------------ sidebar: inputs
def load_demo():
    case = DEMOS[st.session_state.demo]
    if case:
        inp = G.example_inputs(case)
        st.session_state.text = inp["text"]
        st.session_state.patient = inp["patient_id"] or "—"


with st.sidebar:
    st.subheader("New case")
    st.selectbox("Demo case", list(DEMOS), key="demo", on_change=load_demo,
                 help="Validation images with a prepared clinical text. Or upload your own X-ray below.")
    upload = st.file_uploader("Chest X-ray (frontal, PNG/JPG)", type=["png", "jpg", "jpeg"])
    st.text_area("Clinical text (indication / history)", key="text", height=100,
                 placeholder="e.g. 62-year-old woman, shortness of breath, history of CHF")
    st.selectbox("Patient (synthetic, optional)", ["—", *list_patient_ids()], key="patient")
    run_clicked = st.button("Analyse", type="primary")
    st.checkbox("Also run the NIH second opinion", key="nih_auto",
                help="Runs Ahmed's ResNet-18 (trained on NIH ChestX-ray14) on the same X-ray after each analysis. "
                     "Its result is in the 'Second opinion (NIH model)' tab; it never changes the findings, "
                     "the decision or the report.")

    with st.expander("Settings"):
        transport = st.radio("MCP transport", ["In-process (fast)", "stdio subprocesses"],
                             help="Same MCP servers and protocol. In-process keeps the image model loaded "
                                  "between cases; stdio starts each server as its own process.")
        explainer_mode = st.radio("Report writer", ["LLM (Groq), template fallback", "Template only"],
                                  disabled=not os.environ.get("GROQ_API_KEY"),
                                  help="Needs GROQ_API_KEY (.env locally, Secrets on Streamlit Cloud)")
        st.caption("Agents: " + ", ".join(
            f"{n.replace('_agent', '')} = {'fake' if fn.__module__.endswith('fake_agents') else 'real'}"
            for n, fn in G.PARALLEL))
        st.caption(f"Orchestration: {'LangGraph' if HAS_LANGGRAPH else 'sequential runner (LangGraph not installed)'}")


# ------------------------------------------------------------------ run
def image_for_run() -> str | None:
    case = DEMOS[st.session_state.demo]
    if upload is not None:
        path = Path("outputs/uploads") / f"{uuid.uuid4().hex[:8]}{Path(upload.name).suffix.lower()}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(upload.getvalue())
        return path.as_posix()
    if case:
        return G.example_inputs(case)["image_path"]
    return None


if run_clicked:
    image_path = image_for_run()
    if image_path is None:
        st.warning("Choose a demo case or upload an X-ray first (wait until the upload has finished).")
        st.stop()
    case = DEMOS[st.session_state.demo]
    inputs = {"case_id": G.example_inputs(case)["case_id"] if case and upload is None else None,
              "image_path": image_path, "text": st.session_state.text,
              "patient_id": None if st.session_state.patient == "—" else st.session_state.patient}
    os.environ["RADAGENT_MCP"] = "inprocess" if transport.startswith("In-process") else ""
    os.environ["RADAGENT_EXPLAINER"] = "template" if explainer_mode.startswith("Template") else "llm"

    video_slot = st.empty()                        # the cartoon: big, first thing you see after Analyse
    if INTRO_VIDEO.exists():
        with video_slot.container(border=True):
            st.markdown("##### 🤖 The agents are working on your case…")
            _, mid, _ = st.columns([1, 6, 1])
            with mid:
                st.video(str(INTRO_VIDEO), loop=True, autoplay=True, muted=True)
            st.caption("Illustration made with Google Flow. The real steps of this run are listed just below "
                       "and the results appear underneath; the video goes away when you start another case.")
    with st.status("Agents at work…", expanded=True) as status:
        def on_update(node, update):
            for ev in update.get("trace", []):
                st.markdown(trace_line(ev))
        try:
            final = asyncio.run(G.arun(inputs, sequential=not HAS_LANGGRAPH, on_update=on_update))
            status.update(label=f"Done — decision: {final['decision']}", state="complete", expanded=False)
        except Exception as e:                     # noqa: BLE001 — show it, don't crash the app
            status.update(label="Run failed", state="error")
            video_slot.empty()
            st.exception(e)
            st.stop()
    st.session_state.final = final
    if st.session_state.get("nih_auto"):
        with st.spinner("Second opinion: running the NIH model…"):
            st.session_state[f"nih_{final['case_id']}"] = asyncio.run(
                nih_second_opinion(final["image_path"], final["case_id"]))


# ------------------------------------------------------------------ empty state
final = st.session_state.get("final")
if not final:
    st.markdown("#### How it works")
    if CAST_IMAGE.exists():
        col_cast_img, col_cast = st.columns([3, 2], gap="large")
        with col_cast_img:
            st.image(str(CAST_IMAGE))              # shrinks to the column
        with col_cast:
            st.markdown("**Meet the agents**")
            st.markdown(cast_html(), unsafe_allow_html=True)
            st.caption("Illustration made with Google Flow. Click **Analyse** to watch them at work; the real "
                       "agents are Python functions in a LangGraph graph, replayed in the ▶ Agent flow tab.")
    st.markdown(steps_html(), unsafe_allow_html=True)
    st.info("Pick a **demo case** in the left panel (or upload a frontal chest X-ray), then click **Analyse**.")
    st.markdown(f'<div class="ra-foot">{DISCLAIMER} · MSc prototype, Thème 3</div>', unsafe_allow_html=True)
    st.stop()


# ------------------------------------------------------------------ results
NAMES = {f['label']: clinical_name(f['label']) for f in (final.get('fused') or {}).get('findings', [])}
st.markdown(decision_html(final, NAMES), unsafe_allow_html=True)
for r in final["reasons"]:
    if r["severity"] in ("abstain", "warning"):
        st.caption(f"**{r['code']}** — {r['message']}")

tab_flow, tab_analysis, tab_second, tab_report, tab_evidence, tab_trace = st.tabs(
    ["▶ Agent flow", "Analysis", "Second opinion (NIH model)", "Report",
     f"Evidence ({len(final['citations'])} cited)", "Agent trace"])

with tab_flow:
    components.html(flow_html(flow_data(final, NAMES)), height=590)
    st.caption("A replay of this run: every label, count and message comes from the run's own output. "
               "Then open **Analysis** for the X-ray, Grad-CAM and probabilities.")

with tab_analysis:
    left, right = st.columns([5, 6], gap="large")
    with left:
        img = final["image_result"]
        heatmaps = {k: v for k, v in img.get("heatmaps", {}).items() if Path(v).exists()}
        views = {"X-ray": final["image_path"]} | {f"Grad-CAM · {clinical_name(k)}": v for k, v in heatmaps.items()}
        default = 1 if len(views) > 1 else 0
        view = st.radio("View", list(views), index=default, horizontal=True, label_visibility="collapsed")
        shown = views[view]
        if Path(shown).exists():
            st.image(shown, width=IMG_WIDTH)
        else:
            st.info(f"Image file not available here: `{shown}`")
        st.caption("Grad-CAM shows the regions that raised the score. A clue, not a proof."
                   if view.startswith("Grad-CAM") else "Original image as given to the model (frontal view).")
        if img.get("error"):
            st.error(f"Image analysis failed: {img['error']}")

    with right:
        st.markdown("##### Findings")
        if final.get("fused"):
            cards = sorted(final["fused"]["findings"], key=lambda f: (not f["above_threshold"], -f["p_fused"]))
            st.markdown("".join(finding_card_html(f, clinical_name(f["label"])) for f in cards),
                        unsafe_allow_html=True)
            st.caption(f"Combined probability = image evidence shifted by the clinical text (β = {final['fused']['beta']}). "
                       "The black tick on each bar is that condition's decision threshold.")
        else:
            st.info("No image result, so nothing to combine.")

        st.markdown("##### Clinical text")
        tr = final["text_result"]
        with st.container(border=True):
            if tr.get("error"):
                st.warning(f"Text analysis failed: {tr['error']}")
            elif tr["analyzed_text"]:
                st.markdown(highlight_html(tr["analyzed_text"], tr["entities"]), unsafe_allow_html=True)
                st.caption("🟨 symptom · 🟦 history · 🟪 finding · ~~struck~~ = negated"
                           + (" · patient history added" if tr["history_used"] else ""))
            else:
                st.caption("No clinical text given: image evidence only.")
            st.markdown(patient_html(final.get("patient")), unsafe_allow_html=True)

with tab_second:
    st.markdown("##### Second opinion: ResNet-18 trained on NIH ChestX-ray14 (Ahmed)")
    st.caption("A second image model, trained on a different dataset (NIH, 50k images) with its own classes. "
               "It is shown for comparison only: it does not change the findings, the decision or the report.")
    key = f"nih_{final['case_id']}"
    if key not in st.session_state:
        if st.button("Run the NIH model on this X-ray", type="primary"):
            with st.spinner("Loading the NIH model and scoring the image…"):
                st.session_state[key] = asyncio.run(nih_second_opinion(final["image_path"], final["case_id"]))
            st.rerun()
    else:
        nih = st.session_state[key]
        if nih["error"]:
            st.error(f"NIH model failed: {nih['error']}")
        else:
            left, right = st.columns([5, 6], gap="large")
            with left:
                cams = {k: v for k, v in nih["heatmaps"].items() if Path(v).exists()}
                views = {"X-ray": final["image_path"]} | {f"Grad-CAM · {k}": v for k, v in cams.items()}
                view = st.radio("NIH view", list(views), index=1 if len(views) > 1 else 0, horizontal=True,
                                label_visibility="collapsed")
                if Path(views[view]).exists():
                    st.image(views[view], width=IMG_WIDTH)
            with right:
                st.markdown(f"**{nih['pred']['model']}**")
                for f in sorted(nih["pred"]["findings"], key=lambda f: -f["prob"]):
                    flag = " · above its NIH threshold" if f["above_threshold"] else ""
                    st.progress(f["prob"], text=f"{f['label']}: {f['prob']:.2f}{flag}")
                st.caption("Thresholds were tuned on NIH validation images; on Indiana X-rays they flag too often "
                           "(especially Infiltration and Nodule). Read the probabilities rather than the flags.")

                main = {f["label"]: f["prob"] for f in final["image_result"].get("findings", [])}
                both = [f for f in nih["pred"]["findings"] if f["label"] in main]
                if both:
                    st.markdown("##### Where the two models can be compared")
                    st.table([{"Finding": clinical_name(f["label"]),
                               "Main model (Indiana DenseNet)": f"{main[f['label']]:.2f}",
                               "NIH ResNet-18": f"{f['prob']:.2f}"} for f in both])
                    st.caption("Only the classes both models predict. Main-model values are calibrated "
                               "probabilities; NIH values are raw model scores, so compare direction more than "
                               "exact numbers. NIH 'Infiltration' is not the same label as Indiana 'Lung Opacity'.")

with tab_report:
    with st.container(border=True):
        st.markdown(report_for_display(final["report_md"]))
    how = next((e["message"] for e in final["trace"] if e["node"] == "explainer"), "")
    st.caption(how)
    try:
        pdf = report_pdf(final, NAMES)
    except Exception as e:                         # noqa: BLE001 — fall back to the Markdown file
        pdf = None
        st.caption(f"PDF export failed ({type(e).__name__}); the report is offered as Markdown instead.")
    if pdf:
        st.download_button("Download report (PDF)", pdf, file_name=f"{final['case_id']}_report.pdf",
                           mime="application/pdf", type="primary")
    else:
        st.download_button("Download report (.md)", final["report_md"], file_name=f"{final['case_id']}_report.md",
                           mime="text/markdown")

with tab_evidence:
    by_class = final["knowledge"].get("by_class", {})
    if final["knowledge"].get("error"):
        st.warning(f"Knowledge server problem: {final['knowledge']['error']}")
    fused = {f["label"]: f for f in (final.get("fused") or {}).get("findings", [])}
    relevant = [c for c, f in fused.items() if f["above_threshold"] or f["conflict"]]
    others = [c for c in by_class if c not in relevant]
    cited = set(final.get("citations", []))

    def evidence_block(label: str):
        k = by_class[label]
        with st.container(border=True):
            code = k["icd10"].get("code")
            st.markdown(f"**{clinical_name(label)}**" + (f" · ICD-10 `{code}` {k['icd10'].get('label') or ''}" if code else ""))
            if k.get("guideline"):
                st.markdown(f"> {k['guideline']['text']}")
                st.caption(f"Guideline note · [source]({k['guideline']['source']})")
            for r in k["refs"]:
                tag = " · **cited in the report**" if r["pmid"] in cited else ""
                meta = ", ".join(x for x in (r.get("journal"), r.get("year")) if x)
                st.markdown(f"- [PMID {r['pmid']}]({pubmed_url(r['pmid'])}) — {r['title']}"
                            + (f" *({meta})*" if meta else "") + tag)

    if relevant:
        st.caption("Conditions above threshold or in conflict:")
        for label in relevant:
            if label in by_class:
                evidence_block(label)
    else:
        st.caption("No condition above threshold: evidence for every condition is below.")
    if others:
        with st.expander(f"Other conditions ({len(others)})", expanded=not relevant):
            for label in others:
                evidence_block(label)

with tab_trace:
    st.markdown(trace_html(final["trace"]), unsafe_allow_html=True)
    total = sum(e["duration_ms"] for e in final["trace"])
    st.caption(f"{len(final['trace'])} steps · {total} ms in total (image, text and knowledge agents run in parallel)")
    try:
        FinalState.model_validate(final)
        st.success(f"Output matches data contract v{CONTRACT_VERSION}")
    except Exception as e:                          # noqa: BLE001
        st.error(f"Contract violation: {e}")
    with st.expander("Raw output (JSON)"):
        st.json(json.loads(json.dumps(final, default=str)), expanded=False)

st.markdown(f'<div class="ra-foot">{DISCLAIMER} · MSc prototype, Thème 3 · '
            f'<a href="https://github.com/yacine-svg/radagent">source</a></div>', unsafe_allow_html=True)
