"""Text agent model: LLM (Groq) reading the clinical indication. Based on Ahmed's text_nlp.py
(nlp-rad notebook): same signal rules (+1 present/known/suspected/being evaluated, -1 ruled out,
0 not mentioned), temperature 0, JSON output. Adapted to the contract (contracts.md §5):

- the classes come from ml.labels.CLASSES (not Ahmed's NIH five);
- the output is a TextResult: analyzed_text, entities with exact spans, suspected per class;
- the LLM quotes each entity; we locate the quote in analyzed_text ourselves, so spans are always
  exact (an entity the LLM invented, i.e. not found in the text, is dropped).

Input rule 5.1: only the indication (+ patient history added by the Text Agent). Never findings/impression.

Public interface (contracts.md §4): clean(text), analyze_text(text, model=None), to_signal(suspected).
Needs GROQ_API_KEY (and optionally GROQ_MODEL) in the environment.
"""
from __future__ import annotations

import json
import os
import re

from contracts import STATUS_TO_SIGNAL, TextResult
from ml.labels import CLASSES

DEFAULT_MODEL = "openai/gpt-oss-20b"          # Ahmed's default; GROQ_MODEL overrides it
# gpt-oss models "think" before answering and the thinking counts against max_tokens: with too small a
# budget (we had 600) a long indication used it all and Groq returned an EMPTY answer ->
# 400 json_validate_failed. So: low reasoning effort + a 2048-token budget, and if Groq's JSON check
# still fails, one more try without JSON mode, reading the JSON object out of the plain answer.
MAX_TOKENS = 2048
ENTITY_TYPES = ("symptom", "history", "finding")

# What each class covers, for the LLM. Keys must match CLASSES; extra keys are ignored.
HINTS = {
    "Cardiomegaly": "enlarged heart, cardiomegaly; known congestive heart failure (CHF) counts as suspected",
    "Effusion": "pleural effusion, fluid around the lung",
    "Atelectasis": "atelectasis, collapsed lung or lobe",
    "Lung Opacity": "opacity, infiltrate, airspace disease, consolidation, pneumonia",
    "Nodule": "lung nodule, pulmonary nodule",
}


def _system_prompt() -> str:
    findings = "\n".join(f"- {c} ({HINTS.get(c, c)})" for c in CLASSES)
    shape = {c: "positive | negated | absent" for c in CLASSES}
    return f"""You are a careful medical NLP assistant specializing in chest X-ray indications.
You receive only the short clinical indication (sometimes followed by "Patient history: ...").

1. List the clinically relevant entities. For each, copy the words EXACTLY as written in the text
   (same spelling and case, no paraphrase), give its type (symptom, history or finding) and say
   whether it is negated ("no fever" -> "fever", negated true).
2. For each of these findings decide a status:
   - positive  if the text indicates it is present, known, suspected, or being specifically evaluated/followed
   - negated   if the text clearly rules it out or says it is absent
   - absent    if the text does not mention or imply it

Findings:
{findings}

Return ONLY valid JSON in this exact shape:
{{"entities": [{{"text": "...", "type": "symptom", "negated": false}}],
  "suspected": {json.dumps(shape)}}}"""


def clean(text) -> str:
    """Remove the Indiana anonymisation (XXXX) and collapse spaces."""
    if text is None:
        return ""
    t = re.sub(r"X{2,}", " ", str(text))
    return re.sub(r"\s+", " ", t).strip()


def to_signal(suspected: dict) -> dict:
    """{class: "positive"|"negated"|"absent"} -> {class: 1|-1|0}"""
    return {c: STATUS_TO_SIGNAL[suspected.get(c, "absent")] for c in CLASSES}


def _empty(analyzed_text: str = "", error: str | None = None) -> dict:
    return {"analyzed_text": analyzed_text, "entities": [], "suspected": {c: "absent" for c in CLASSES},
            "history_used": False, "error": error}


def _locate(entities: list, text: str) -> list[dict]:
    """Turn the LLM's quoted entities into contract entities with exact [start, end) spans."""
    out, used = [], []
    low = text.lower()
    for e in entities if isinstance(entities, list) else []:
        if not isinstance(e, dict):
            continue
        quote = str(e.get("text", "")).strip()
        if not quote:
            continue
        start = -1
        for hay, needle in ((text, quote), (low, quote.lower())):       # exact first, then case-insensitive
            pos = hay.find(needle)
            while pos != -1 and any(s < pos + len(needle) and pos < t for s, t in used):
                pos = hay.find(needle, pos + 1)                         # skip spans already taken
            if pos != -1:
                start = pos
                break
        if start == -1:
            continue                                                    # not in the text: drop it
        end = start + len(quote)
        etype = e.get("type") if e.get("type") in ENTITY_TYPES else "finding"
        out.append({"text": text[start:end], "type": etype, "negated": bool(e.get("negated", False)),
                    "span": [start, end]})
        used.append((start, end))
    return sorted(out, key=lambda e: e["span"][0])


def _client():
    from groq import Groq
    return Groq(api_key=os.environ["GROQ_API_KEY"])


def _ask(client, model: str, analyzed: str, json_mode: bool) -> str:
    kwargs = dict(model=model, temperature=0.0, max_tokens=MAX_TOKENS,
                  messages=[{"role": "system", "content": _system_prompt()},
                            {"role": "user", "content": f"Indication: {analyzed}"}])
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if "gpt-oss" in model:
        kwargs["extra_body"] = {"reasoning_effort": "low"}              # fewer thinking tokens
    return client.chat.completions.create(**kwargs).choices[0].message.content or ""


def _parse(content: str) -> dict:
    """The JSON object in the answer (plain-text answers may wrap it in prose or ``` fences)."""
    content = (content or "").strip()
    if not content:
        raise ValueError("empty answer from the LLM")
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object in the LLM answer") from None
        return json.loads(content[start:end + 1])


def analyze_text(text: str, model: str | None = None, client=None) -> dict:
    """Contract TextResult as a dict. Never raises: problems go into "error" (rule 6.1)."""
    analyzed = clean(text)
    if not analyzed:
        return _empty()
    try:
        client = client or _client()
        model = model or os.environ.get("GROQ_MODEL") or DEFAULT_MODEL
        try:
            raw = _parse(_ask(client, model, analyzed, json_mode=True))
        except Exception as e:                                           # noqa: BLE001
            if "json_validate_failed" not in str(e) and not isinstance(e, ValueError):
                raise
            raw = _parse(_ask(client, model, analyzed, json_mode=False))  # one retry without JSON mode
        sus = raw.get("suspected", {}) if isinstance(raw, dict) else {}
        suspected = {c: sus.get(c) if sus.get(c) in STATUS_TO_SIGNAL else "absent" for c in CLASSES}
        result = {"analyzed_text": analyzed, "entities": _locate(raw.get("entities", []), analyzed),
                  "suspected": suspected, "history_used": False, "error": None}
        TextResult.model_validate(result)                                # contract check (rule 3.1)
        return result
    except Exception as e:                                               # noqa: BLE001
        return _empty(error=f"{type(e).__name__}: {e}")                  # contract §5: as empty + error
