"""Gemini faithfulness judge (agents/judge.py) with a fake Gemini client. No network."""
import json
import types

import pytest

import agents.explainer as E
import agents.graph as G
import agents.judge as J
from contracts import DISCLAIMER, REPORT_SECTIONS, FinalState
from tests.test_explainer_app import fake_client

INVENTED = "The image shows a large left-sided tension pneumothorax."


@pytest.fixture(autouse=True)
def fake_agents_only(monkeypatch):
    monkeypatch.setattr(G, "PARALLEL", G.select_agents(fake=True))


def llm_report_with(extra_sentence=""):
    body = {h: "Cardiomegaly is suggested by the image." for h in REPORT_SECTIONS}
    body[REPORT_SECTIONS[1]] = f"- Cardiomegaly is suggested by the image. {extra_sentence}".strip()
    body["## References"] = "None."
    body["## Disclaimer"] = DISCLAIMER
    return "\n\n".join(f"{h}\n{body[h]}" for h in REPORT_SECTIONS)


def fake_gemini(answer=None, error=None, seen=None):
    def generate_content(model, contents, config):
        if error:
            raise error
        if seen is not None:
            seen.update(model=model, contents=json.loads(contents), config=config)
        return types.SimpleNamespace(text=json.dumps(answer))
    return types.SimpleNamespace(models=types.SimpleNamespace(generate_content=generate_content))


def run(monkeypatch, report, judge):
    monkeypatch.setattr(E, "make_llm", lambda: fake_client(report))
    monkeypatch.setattr(J, "make_judge", lambda: judge)
    final = G.run_sequential(G.example_inputs("conflict"))
    FinalState.model_validate(final)
    return final, final["trace"][-1]


def test_unsupported_sentence_is_removed_and_guards_still_hold(monkeypatch):
    seen = {}
    judge = fake_gemini({"checked": 7, "unsupported": [{"sentence": INVENTED, "reason": "not in evidence"}]}, seen=seen)
    final, ev = run(monkeypatch, llm_report_with(INVENTED), judge)
    assert INVENTED not in final["report_md"]
    assert "Cardiomegaly is suggested by the image." in final["report_md"]
    assert final["report_md"].rstrip().endswith(DISCLAIMER)
    assert "1 unsupported sentence(s) removed" in ev["message"] and ev["tool"] == "groq"
    assert "decision" in seen["contents"]["evidence"] and "## References" not in seen["contents"]["report"]


def test_all_supported_keeps_the_report(monkeypatch):
    report = llm_report_with()
    final, ev = run(monkeypatch, report, fake_gemini({"checked": 6, "unsupported": []}))
    assert "all supported" in ev["message"] and "Cardiomegaly is suggested" in final["report_md"]


def test_judge_rejecting_most_sentences_falls_back_to_template(monkeypatch):
    flagged = [{"sentence": "Cardiomegaly is suggested by the image.", "reason": "x"}] * 5
    final, ev = run(monkeypatch, llm_report_with(), fake_gemini({"checked": 6, "unsupported": flagged}))
    assert "template (judge fallback)" in ev["message"] and ev["tool"] is None
    assert final["report_md"].rstrip().endswith(DISCLAIMER)


def test_judge_error_keeps_the_llm_report(monkeypatch):
    final, ev = run(monkeypatch, llm_report_with(INVENTED), fake_gemini(error=TimeoutError("slow")))
    assert "Gemini judge unavailable (TimeoutError)" in ev["message"] and INVENTED in final["report_md"]


def test_no_gemini_key_means_no_judge(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert J.make_judge() is None
    final, ev = run(monkeypatch, llm_report_with(), None)
    assert "judge" not in ev["message"]


def test_headings_and_short_quotes_are_never_removed():
    report = llm_report_with()
    patched, removed = J._remove(report, [REPORT_SECTIONS[0], "short", "not in the report at all."])
    assert removed == 0 and patched.count("## ") == report.count("## ")


class FakeGoogleError(Exception):
    def __init__(self, code, status, message):
        super().__init__(message)
        self.code, self.status, self.message = code, status, message


def test_quota_on_the_first_model_retries_the_fallback_model(monkeypatch):
    tried = []

    def generate_content(model, contents, config):
        tried.append(model)
        if len(tried) == 1:
            raise FakeGoogleError(429, "RESOURCE_EXHAUSTED", "Quota exceeded for this model")
        return types.SimpleNamespace(text=json.dumps({"checked": 5, "unsupported": []}))
    gemini = types.SimpleNamespace(models=types.SimpleNamespace(generate_content=generate_content))
    final, ev = run(monkeypatch, llm_report_with(), gemini)
    assert tried == [J.DEFAULT_MODEL, *J.FALLBACK_MODELS] and "all supported" in ev["message"]


def test_bad_key_is_not_retried_and_the_trace_says_why(monkeypatch):
    err = FakeGoogleError(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.")
    final, ev = run(monkeypatch, llm_report_with(), fake_gemini(error=err))
    assert "Gemini judge unavailable (FakeGoogleError 400 INVALID_ARGUMENT: API key not valid" in ev["message"]
