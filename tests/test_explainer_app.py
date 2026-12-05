"""B6 tests: LLM explainer guards (fake Groq client) + app render helpers. No network, no Streamlit."""
import types
from pathlib import Path

import pytest

import agents.explainer as E
import agents.graph as G
from app.render import CAST, cast_html, cited_refs, decision_banner, finding_label, highlight_html, report_for_display, trace_line
from contracts import DISCLAIMER, REPORT_SECTIONS, FinalState


@pytest.fixture(autouse=True)
def fake_agents_only(monkeypatch):
    monkeypatch.setattr(G, "PARALLEL", G.select_agents(fake=True))


def fake_client(content=None, error=None):
    def create(**kwargs):
        if error:
            raise error
        assert kwargs["temperature"] == 0 and "JSON" in kwargs["messages"][0]["content"]
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))])
    return types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))


def good_report(pmids, extra=""):
    body = {h: "text" for h in REPORT_SECTIONS}
    body["## References"] = "\n".join(f"- PMID: {p}" for p in pmids) + extra
    body["## Disclaimer"] = DISCLAIMER
    return "\n\n".join(f"{h}\n{body[h]}" for h in REPORT_SECTIONS)


def run_with(monkeypatch, client, case="conflict"):
    monkeypatch.setattr(E, "make_llm", lambda: client)
    final = G.run_sequential(G.example_inputs(case))
    FinalState.model_validate(final)
    return final, final["trace"][-1]["message"]


def test_no_key_uses_template(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    final = G.run_sequential(G.example_inputs("conflict"))
    assert "(template)" in final["trace"][-1]["message"]


def test_llm_report_is_used_when_grounded(monkeypatch):
    final, msg = run_with(monkeypatch, fake_client(good_report(["90000001"])))
    assert "(LLM)" in msg and final["citations"] == ["90000001"]


def test_unknown_pmid_is_removed(monkeypatch):
    final, msg = run_with(monkeypatch, fake_client(good_report(["90000001"], "\n- PMID: 12345678 invented")))
    assert "(LLM)" in msg and "12345678" not in final["report_md"] and final["citations"] == ["90000001"]


def test_pmid_format_is_normalised(monkeypatch):
    final, _ = run_with(monkeypatch, fake_client(good_report([]).replace("## References\n", "## References\n- PMID 90000001\n")))
    assert final["citations"] == ["90000001"]


def test_missing_heading_falls_back_to_template(monkeypatch):
    final, msg = run_with(monkeypatch, fake_client(good_report(["90000001"]).replace("## Points of attention", "## Notes")))
    assert "LLM fallback: GroundingError" in msg


def test_disclaimer_is_enforced(monkeypatch):
    final, _ = run_with(monkeypatch, fake_client(good_report([]).replace(DISCLAIMER, "No worries.")))
    assert final["report_md"].rstrip().endswith(DISCLAIMER) and "No worries" not in final["report_md"]


def test_llm_error_falls_back_to_template(monkeypatch):
    final, msg = run_with(monkeypatch, fake_client(error=TimeoutError("slow")))
    assert "LLM fallback: TimeoutError" in msg


def test_evidence_only_contains_relevant_references():
    final = G.run_sequential(G.example_inputs("conflict"))
    ev = E.evidence(final)
    assert {r["about"] for r in ev["references"]} == {"Cardiomegaly", "Lung Opacity"}     # above threshold
    assert set(ev["icd10"]) == {"Cardiomegaly", "Lung Opacity"} and ev["decision"] == "ok"


# ------------------------------------------------------------------ render helpers
def test_highlight_escapes_and_marks():
    html = highlight_html("<b>no</b> effusion, cough", [
        {"text": "effusion", "type": "finding", "negated": True, "span": [10, 18]},
        {"text": "cough", "type": "symptom", "negated": False, "span": [20, 25]}])
    assert "&lt;b&gt;" in html and "<s>effusion</s>" in html and html.count("<mark") == 2


def test_render_helpers_on_a_real_run():
    final = G.run_sequential(G.example_inputs("abstain"))
    assert decision_banner(final)[0] == "error"
    assert all("⚠" in finding_label(f) for f in final["fused"]["findings"] if f["conflict"])
    assert {r["pmid"] for r in cited_refs(final)} == set(final["citations"])
    assert trace_line(final["trace"][0]).startswith("🧭 **router**")


def test_report_for_display_shrinks_only_headings():
    final = G.run_sequential(G.example_inputs("conflict"))
    shown = report_for_display(final["report_md"])
    assert "#### Summary" in shown and "\n## " not in shown and DISCLAIMER in shown


def test_evidence_gives_clinical_names_from_the_notes():
    ev = E.evidence(G.run_sequential(G.example_inputs("conflict")))
    assert ev["names"]["Effusion"] == "Pleural effusion"
    assert set(ev["names"]) == {f["label"] for f in ev["findings"]}


def test_template_reference_without_journal_has_no_empty_parentheses():
    final = G.run_sequential(G.example_inputs("agreement"))
    final["knowledge"]["by_class"]["Cardiomegaly"]["refs"][0]["journal"] = ""
    report, _ = E.build_template_report(final)
    line = next(l for l in report.splitlines() if l.startswith("- PMID: 90000001"))
    assert "(, " not in line and "(2024)" in line


# ------------------------------------------------------------------ UI v2 helpers
def test_decision_view_tones_for_the_three_demos():
    from app.render import decision_view
    tones = {c: decision_view(G.run_sequential(G.example_inputs(c)))[0] for c in ("agreement", "conflict", "abstain")}
    assert tones == {"agreement": "ok", "conflict": "warn", "abstain": "stop"}


def test_finding_card_shows_threshold_marker_and_text_signal():
    from app.render import finding_card_html
    f = next(x for x in G.run_sequential(G.example_inputs("conflict"))["fused"]["findings"] if x["conflict"])
    card = finding_card_html(f, "Cardiomegaly")
    assert f"left:calc({f['threshold'] * 100:.1f}% - 1px)" in card
    assert "text contradicts" in card and "⚠ conflict" in card


def test_trace_html_escapes_messages():
    from app.render import trace_html
    out = trace_html([{"node": "router", "message": "<script>x</script>", "duration_ms": 3, "tool": None}])
    assert "<script>" not in out and "&lt;script&gt;" in out


# ------------------------------------------------------------------ agent-flow animation
def test_flow_data_reflects_the_run():
    from app.agent_flow import flow_data
    d = flow_data(G.run_sequential(G.example_inputs("abstain")))
    assert d["critic"]["decision"] == "abstain" and d["critic"]["blocking"] == ["uncertain_conflict"]
    assert d["fusion"]["conflicts"] == 1 and d["image"]["n"] == 4 and d["text"]["patient"] == "P999"
    assert d["text"]["patient_found"] is False and "abstain" in d["events"]


def test_flow_html_embeds_data_safely():
    from app.agent_flow import flow_html
    page = flow_html({"x": "</script><script>alert(1)</script>"})
    assert page.count("</script>") == 1 and "__DATA__" not in page


def test_cast_key_names_every_agent_and_the_intro_assets_exist():
    html = cast_html()
    for role in ("router", "image agent", "text agent", "knowledge agent", "fusion", "critic", "report writer"):
        assert role in html
    assert html.count('class="ra-dot"') == len(CAST)
    root = Path(__file__).resolve().parent.parent
    assert (root / "app/static/intro.mp4").stat().st_size < 5_000_000          # small enough for git
    assert (root / "app/static/agents_cast.jpg").exists()


def test_flow_shows_the_gemini_judge_only_when_it_checked_the_report():
    from app.agent_flow import _judge_note, flow_data, flow_html
    ran = _judge_note("Report written (LLM) — 2 reference(s) cited; Gemini judge: 9 sentence(s) checked, all supported")
    assert ran == {"ran": True, "note": "Gemini judge: 9 sentence(s) checked, all supported"}
    assert not _judge_note("Report written (template) — 1 reference(s) cited")["ran"]
    assert not _judge_note("Report written (LLM) — 1 reference(s) cited; Gemini judge unavailable (APIError)")["ran"]
    d = flow_data(G.run_sequential(G.example_inputs("agreement")))
    assert d["judge"] == {"ran": False, "note": ""}                    # template report: nothing to check
    assert "Gemini judge" in flow_html(d)


def test_report_pdf_for_every_demo_case_even_without_image_files():
    import json

    import pytest
    pytest.importorskip("reportlab")               # the 'contract' CI job installs only the contract deps
    from app.report_pdf import report_pdf
    root = Path(__file__).resolve().parent.parent
    for case in ("agreement", "conflict_warning", "abstain"):
        final = json.loads((root / "examples" / f"case_{case}.json").read_text())
        pdf = report_pdf(final, {"Cardiomegaly": "Cardiomegaly"})
        assert pdf.startswith(b"%PDF") and len(pdf) > 5_000
    bare = json.loads((root / "examples" / "case_agreement.json").read_text())
    bare.update(image_path="missing.png", fused=None, report_md="## Summary\n**Bold** and [link](https://pubmed.ncbi.nlm.nih.gov/1/) — “quotes” β")
    assert report_pdf(bare).startswith(b"%PDF")


def test_rate_limited_main_model_uses_the_fallback_groq_model(monkeypatch):
    import agents.explainer as E

    class RateLimitError(Exception):
        status_code = 429
    models = []

    def create(**kwargs):
        models.append(kwargs["model"])
        if len(models) == 1:
            raise RateLimitError("tokens per day")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(
            content=good_report([])))])
    monkeypatch.setattr(E, "make_llm", lambda: types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))))
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    final = G.run_sequential(G.example_inputs("agreement"))
    ev = next(e for e in final["trace"] if e["node"] == "explainer")
    assert models == [E.DEFAULT_MODEL, E.FALLBACK_MODEL]
    assert ev["message"].startswith("Report written (LLM)") and E.FALLBACK_MODEL in ev["message"]
