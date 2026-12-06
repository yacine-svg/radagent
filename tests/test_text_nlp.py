"""ml/text_nlp.py without calling Groq: a fake client returns canned LLM JSON."""
import json
from types import SimpleNamespace

from contracts import TextResult
from ml.labels import CLASSES
from ml.text_nlp import analyze_text, clean, to_signal


class FakeClient:
    def __init__(self, payload):
        content = payload if isinstance(payload, str) else json.dumps(payload)
        msg = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: msg))


def test_clean_removes_anonymisation():
    assert clean("XXXX-year-old  woman,   XXXX pain") == "-year-old woman, pain"
    assert clean(None) == ""


def test_spans_are_exact_and_invented_entities_dropped():
    text = "XXXX-year-old woman, History of CHF, no fever"
    llm = {"entities": [{"text": "history of CHF", "type": "history", "negated": False},   # case differs
                        {"text": "fever", "type": "symptom", "negated": True},
                        {"text": "pneumonia", "type": "finding", "negated": False}],         # not in text
           "suspected": {CLASSES[0]: "positive", "NotAClass": "positive"}}
    r = analyze_text(text, client=FakeClient(llm))
    TextResult.model_validate(r)
    assert r["error"] is None
    assert [e["text"] for e in r["entities"]] == ["History of CHF", "fever"]
    for e in r["entities"]:
        assert r["analyzed_text"][e["span"][0]:e["span"][1]] == e["text"]
    assert r["entities"][1]["negated"] is True
    assert set(r["suspected"]) == set(CLASSES) and r["suspected"][CLASSES[0]] == "positive"


def test_bad_llm_output_becomes_error_not_exception():
    r = analyze_text("shortness of breath", client=FakeClient("not json"))
    TextResult.model_validate(r)
    assert r["error"] and r["analyzed_text"] == "" and r["entities"] == []


def test_empty_text_and_signal():
    r = analyze_text("   ")
    TextResult.model_validate(r)
    assert r["error"] is None and r["analyzed_text"] == ""
    assert to_signal({CLASSES[0]: "negated"}) == {c: (-1 if c == CLASSES[0] else 0) for c in CLASSES}


class JsonModeFailsClient:
    """Groq's JSON check fails (empty generation) in JSON mode; the plain answer wraps the JSON in prose."""
    def __init__(self, payload):
        self.calls = []
        reply = "Here is the analysis:\n```json\n" + json.dumps(payload) + "\n```"
        msg = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

        def create(**kw):
            self.calls.append(kw)
            if "response_format" in kw:
                raise RuntimeError("Error code: 400 - {'error': {'code': 'json_validate_failed', 'failed_generation': ''}}")
            return msg
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def test_json_validate_failed_retries_without_json_mode():
    llm = {"entities": [{"text": "atelectasis", "type": "finding", "negated": False}],
           "suspected": {c: ("positive" if c == "Atelectasis" else "absent") for c in CLASSES}}
    client = JsonModeFailsClient(llm)
    r = analyze_text("Suspected atelectasis.", model="openai/gpt-oss-120b", client=client)
    assert r["error"] is None and r["entities"][0]["text"] == "atelectasis"
    assert len(client.calls) == 2 and "response_format" not in client.calls[1]


def test_gpt_oss_gets_low_reasoning_and_a_big_token_budget():
    seen = {}
    msg = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"entities": [], "suspected": {}})))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: seen.update(kw) or msg)))
    analyze_text("Cough.", model="openai/gpt-oss-120b", client=client)
    assert seen["max_tokens"] >= 2048 and seen["extra_body"] == {"reasoning_effort": "low"}


def test_empty_answer_twice_is_an_error_not_an_exception():
    r = analyze_text("Cough.", client=FakeClient(""))
    assert r["error"] and "empty answer" in r["error"]
