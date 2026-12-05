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


def test_batch_mode_checks_each_text_like_single_mode():
    from ml.text_nlp import analyze_batch
    texts = ["XXXX-year-old woman, History of CHF", "  ", "Cough. No effusion.", "Chest pain"]
    llm = {"results": [
        {"id": "0", "entities": [["history of CHF", "history", False], ["pneumonia", "finding", False]],
         "positive": [CLASSES[0], "NotAClass"], "negated": []},
        {"id": "2", "entities": [["effusion", "finding", True]], "positive": [], "negated": [CLASSES[1]]}]}
    out = analyze_batch(texts, client=FakeClient(llm))
    assert len(out) == 4
    for r in out:
        TextResult.model_validate(r)
    assert [e["text"] for e in out[0]["entities"]] == ["History of CHF"]          # verbatim, invented one dropped
    assert out[0]["suspected"][CLASSES[0]] == "positive"
    assert out[1]["analyzed_text"] == "" and out[1]["error"] is None             # empty text, no call needed
    assert out[2]["suspected"][CLASSES[1]] == "negated" and out[2]["entities"][0]["negated"] is True
    assert out[3]["error"] == "missing from the batch answer"                    # skipped by the model -> retried later


def test_batch_mode_bad_answer_is_an_error_for_every_text():
    from ml.text_nlp import analyze_batch
    out = analyze_batch(["Cough", "Dyspnea"], client=FakeClient("not json"))
    assert all(r["error"] for r in out)
