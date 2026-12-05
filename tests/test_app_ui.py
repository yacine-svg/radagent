"""B6: the Streamlit page itself, driven headlessly with streamlit.testing (skipped if Streamlit is missing)."""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import agents.graph as G  # noqa: E402

APP = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")

DEMO = {"agreement": "Agreement — cardiomegaly + CHF history",
        "conflict": "Conflict — warning (image 0.86, text says no)",
        "abstain": "Conflict — abstention (image 0.75, text says no)"}
TITLE = {"agreement": "Probable finding(s)", "conflict": "Conclusion with a warning",
         "abstain": "No conclusion — referred for clinician review"}


@pytest.fixture(autouse=True)
def fake_agents_template_report(monkeypatch):
    monkeypatch.setattr(G, "PARALLEL", G.select_agents(fake=True))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def test_empty_page_renders():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("How it works" in m.value for m in at.markdown)
    assert len(at.get("video")) == 0                     # the cartoon plays only while a case is analysed
    assert any("Meet the agents" in m.value for m in at.markdown)   # the lineup + colour key


@pytest.mark.parametrize("case", list(DEMO))
def test_demo_case_end_to_end(case):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox(key="demo").set_value(DEMO[case]).run()
    assert at.text_area(key="text").value == G.example_inputs(case)["text"]
    at.button[0].click().run()
    assert not at.exception
    assert any(TITLE[case] in m.value for m in at.markdown)
    assert len(at.tabs) == 6
    assert "Second opinion (NIH model)" in [t.label for t in at.tabs]
    assert any(b.label == "Run the NIH model on this X-ray" for b in at.button)   # on demand, not auto-run
    assert any(c.label == "Also run the NIH second opinion" and not c.value for c in at.checkbox)  # off by default
    assert any("matches data contract" in s.value for s in at.success)
    assert len(at.get("video")) == 0                     # removed once the results are shown
