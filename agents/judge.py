"""Faithfulness judge: a second, independent LLM (Google Gemini) checks the LLM-written report.

The explainer's report is written by Groq from the evidence JSON and already passes 3 structural guards
(headings, known PMIDs, disclaimer). The guards cannot see a sentence that states something the evidence
does not support ("the image shows a large effusion" when p_image = 0.05). The judge can:

1. Gemini receives the SAME evidence JSON and the report, and lists the sentences the evidence does not
   support, quoting them exactly.
2. The code removes those sentences (only quotes found verbatim, never a heading, a reference line or
   the disclaimer), then re-applies the 3 guards.
3. If the judge flags more than half of the checked sentences, the report is not patched: the
   deterministic template report (built only from the evidence) is used instead.

Never raises: no GEMINI_API_KEY, a timeout or a bad answer -> the report is kept as it is, and the
trace says why. Model: GEMINI_MODEL (default below). A different vendor from the writer on purpose,
so the two models are less likely to share the same mistake.
"""
from __future__ import annotations

import json
import os
import re

from contracts import REPORT_SECTIONS

DEFAULT_MODEL = "gemini-3.5-flash-lite"
REFERENCES_H, DISCLAIMER_H = REPORT_SECTIONS[-2], REPORT_SECTIONS[-1]
MAX_SHARE_FLAGGED = 0.5

JUDGE_SYSTEM = """You check a radiology decision-support report against the evidence it was written from.
You receive JSON with "evidence" (the only facts available) and "report" (Markdown).

For every sentence of the report (ignore headings, the references list and the disclaimer), decide whether
the evidence supports it. A sentence is UNSUPPORTED if it states a finding, probability, location, cause,
severity, patient fact, text finding or reference that is not in the evidence, or that contradicts it.
Hedged wording ("may", "suggests") is fine when the evidence gives that probability or signal.

Return ONLY JSON: {"checked": <number of sentences you checked>,
                   "unsupported": [{"sentence": "<the sentence copied EXACTLY from the report>", "reason": "<short>"}]}"""


def make_judge():
    """google-genai client, or None when the judge is not configured (tests replace this function)."""
    if os.environ.get("RADAGENT_JUDGE") == "off" or not os.environ.get("GEMINI_API_KEY"):
        return None
    from google import genai
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _checkable(report: str) -> str:
    """The part of the report the judge may edit: everything before the references section."""
    return report.partition(REFERENCES_H)[0]


def _remove(report: str, sentences: list[str]) -> tuple[str, int]:
    body, sep, tail = report.partition(REFERENCES_H)
    removed = 0
    for s in sentences:
        s = s.strip()
        if len(s) < 12 or s.startswith("#") or s not in body:            # too short to be safe, a heading, or not verbatim
            continue
        body = body.replace(s, "", 1)
        removed += 1
    body = re.sub(r"^[ \t]*[-*][ \t]*$\n?", "", body, flags=re.M)       # bullets left empty
    body = re.sub(r"[ \t]{2,}", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body + sep + tail, removed


# Tried in order after GEMINI_MODEL / DEFAULT_MODEL when Google answers "model not found" (404) or
# "quota exhausted" (429): free-tier quotas are per model, so a second model often still answers.
FALLBACK_MODELS = ("gemini-3.1-flash-lite",)


def _generate(client, contents: str, config: dict):
    models = list(dict.fromkeys([os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL, *FALLBACK_MODELS]))
    for i, model in enumerate(models):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except Exception as e:                                           # noqa: BLE001 — retried or re-raised
            if getattr(e, "code", None) not in (404, 429) or i == len(models) - 1:
                raise


def why(e: Exception) -> str:
    """Short, safe reason for the trace: class, HTTP code, Google status and the start of the message."""
    parts = [type(e).__name__, str(getattr(e, "code", "") or ""), str(getattr(e, "status", "") or "")]
    msg = str(getattr(e, "message", "") or "").replace(";", ",").replace("\n", " ").strip()
    return " ".join(x for x in parts if x) + (f": {msg[:90]}" if msg else "")


def judge_report(report: str, ev: dict, client, ground, allowed_pmids: set[str]) -> tuple[str | None, str]:
    """Returns (new report or None to keep / fall back, trace note).
    new report = None and note starting with 'fallback' -> the caller uses the template report."""
    r = _generate(client, json.dumps({"evidence": ev, "report": _checkable(report)}, ensure_ascii=False),
                  {"system_instruction": JUDGE_SYSTEM, "temperature": 0, "response_mime_type": "application/json"})
    out = json.loads(r.text or "{}")
    flagged = [u.get("sentence", "") for u in out.get("unsupported", []) if isinstance(u, dict)]
    checked = int(out.get("checked") or 0)
    if not flagged:
        return report, f"Gemini judge: {checked} sentence(s) checked, all supported"
    if checked and len(flagged) / checked > MAX_SHARE_FLAGGED:
        return None, f"fallback: Gemini judge flagged {len(flagged)} of {checked} sentences"
    patched, removed = _remove(report, flagged)
    if removed == 0:
        return report, f"Gemini judge: {checked} checked, {len(flagged)} flagged but not quoted verbatim, kept"
    patched, _ = ground(patched, allowed_pmids)                          # the 3 guards again
    return patched, f"Gemini judge: {checked} checked, {removed} unsupported sentence(s) removed"
