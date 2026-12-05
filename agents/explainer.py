"""Abstain node + explainer node.

The explainer writes the English report in two possible ways:
  1. LLM (Groq), when GROQ_API_KEY is set: it only sees the evidence JSON, and its output goes
     through 3 grounding guards (fixed headings, only known PMIDs, exact disclaimer);
  2. TEMPLATE: deterministic, built only from the evidence. Used when there is no key,
     when RADAGENT_EXPLAINER=template, or as the fallback whenever the LLM fails a guard.
Either way the app always returns a valid, grounded report.
"""
from __future__ import annotations

import json
import os
import re
import time

from contracts import DISCLAIMER, PMID_PATTERN, REPORT_SECTIONS
from agents.common import event
from servers.knowledge import clinical_name

SUMMARY, IMAGE, CLINICAL, ATTENTION, REFERENCES, DISCLAIMER_H = REPORT_SECTIONS
DEFAULT_MODEL = "openai/gpt-oss-120b"
# Groq rate limits are per model: when the main model is rate-limited, ask this one (GROQ_FALLBACK_MODEL overrides).
FALLBACK_MODEL = "openai/gpt-oss-20b"


def abstain(state: dict) -> dict:
    t0 = time.perf_counter()
    return {"trace": [event("abstain", "Insufficient or contradictory evidence — referred for clinician review", t0)]}


def _first_ref(by_class: dict, label: str):
    refs = by_class.get(label, {}).get("refs", [])
    return refs[0] if refs else None


def build_template_report(state: dict) -> tuple[str, list[str]]:
    fused = state.get("fused")
    reasons = state.get("reasons", [])
    by_class = state["knowledge"].get("by_class", {})
    image = state["image_result"]
    text = state["text_result"]
    heatmaps = image.get("heatmaps", {})

    positives = [f for f in (fused or {}).get("findings", []) if f["above_threshold"]]
    conflict_labels = [r["label"] for r in reasons if r["code"] in ("conflict", "uncertain_conflict")]

    # references: first reference of every positive or conflicting class
    cited, refs_lines = [], []
    for label in [f["label"] for f in positives] + conflict_labels:
        ref = _first_ref(by_class, label)
        if ref and ref["pmid"] not in cited:
            cited.append(ref["pmid"])
            source = ", ".join(str(x) for x in (ref.get("journal"), ref.get("year")) if x)   # skip empty parts
            refs_lines.append(f"- PMID: {ref['pmid']} — {ref['title']}" + (f" ({source})" if source else "")
                              + f" [{clinical_name(label)}]")

    # Summary
    if state["decision"] == "abstain":
        blocking = "; ".join(r["message"] for r in reasons if r["severity"] == "abstain")
        summary = f"The system does not conclude: {blocking} Review by a radiologist is recommended."
    elif positives:
        summary = ("Probable finding(s): " + ", ".join(f"{clinical_name(f['label'])} (combined probability "
                                                        f"{f['p_fused']:.2f})" for f in positives) + ".")
    else:
        summary = "No finding above the decision thresholds."

    # Image findings
    if image.get("error") is not None:
        obs = f"Image analysis unavailable: {image['error']}"
    else:
        lines = []
        for f in fused["findings"]:
            mark = "above threshold" if f["above_threshold"] else "below threshold"
            cam = " — Grad-CAM map available" if f["label"] in heatmaps else ""
            lines.append(f"- {clinical_name(f['label'])}: image {f['p_image']:.2f} → combined {f['p_fused']:.2f} "
                         f"(threshold {f['threshold']:.2f}, {mark}){cam}")
        obs = "\n".join(lines)

    # Clinical context
    if text.get("error") is not None:
        clinical = f"Text analysis unavailable ({text['error']}); image evidence only."
    elif not text["analyzed_text"]:
        clinical = "No clinical text given."
    else:
        ents = [f"- {e['text']} ({e['type']}{', negated' if e['negated'] else ''})" for e in text["entities"]]
        clinical = (f"Analysed text: “{text['analyzed_text']}”\n" + ("\n".join(ents) if ents else "- no entity extracted")
                    + ("\n\nThe patient's history was added to the text." if text["history_used"] else ""))

    # Points of attention
    vig = [f"- {r['message']}" for r in reasons if r["severity"] in ("abstain", "warning")]
    vig += [f"- Note: {r['message']}" for r in reasons if r["severity"] == "info"]
    icd = [f"{by_class[f['label']]['icd10']['code']} ({clinical_name(f['label'])})" for f in positives
           if by_class.get(f["label"], {}).get("icd10", {}).get("code")]
    if icd:
        vig.append("- Indicative ICD-10 codes: " + ", ".join(icd))
    vigilance = "\n".join(vig) or "- None."

    body = {SUMMARY: summary, IMAGE: obs, CLINICAL: clinical, ATTENTION: vigilance,
            REFERENCES: "\n".join(refs_lines) or "- (none)", DISCLAIMER_H: DISCLAIMER}
    report = "\n\n".join(f"{h}\n{body[h]}" for h in REPORT_SECTIONS) + "\n"
    return report, cited


def _minimal_report(error: str) -> str:
    body = {h: "- (unavailable)" for h in REPORT_SECTIONS}
    body[SUMMARY] = f"The report could not be generated ({error}). Review by a radiologist is recommended."
    body[DISCLAIMER_H] = DISCLAIMER
    return "\n\n".join(f"{h}\n{body[h]}" for h in REPORT_SECTIONS) + "\n"


# ------------------------------------------------------------------ LLM explainer
LLM_SYSTEM = f"""You write the report of a chest X-ray DECISION-SUPPORT assistant.
You receive ONLY a JSON of evidence produced by other agents. Strict rules:
1. Write in English, in Markdown, with EXACTLY these 6 headings, in this order, and no other heading:
{chr(10).join(REPORT_SECTIONS)}
2. Use only the information in the JSON. Never invent a finding, number, history item or reference.
3. Name each finding with its clinical name given in "names" (e.g. "Pleural effusion", never "pleurisy").
4. If "decision" is "ok": the Summary presents the findings with "above_threshold": true as "probable", with their
   combined probability, or says that no finding exceeds the thresholds. Do NOT write that the system does not conclude.
   If "decision" is "abstain": the Summary says clearly that the system does not conclude, and why (from "reasons").
5. Every item of "reasons" (conflicts, warnings) appears under "{ATTENTION[3:]}", rephrased in plain English.
6. Under "{REFERENCES[3:]}", one line per reference given in "references": "- PMID: 12345678 — title (journal, year)",
   leaving out the journal or the year when empty. No other PMID.
7. Never write the JSON field names (p_image, p_fused, s_text, above_threshold…): write "image probability",
   "combined probability", "threshold". Round probabilities to 2 decimals.
8. The "{DISCLAIMER_H}" section contains exactly this sentence: {DISCLAIMER}
9. Cautious tone: never a definitive diagnosis, no treatment advice."""


def evidence(state: dict) -> dict:
    """The only thing the LLM sees: the evidence relevant to this case, nothing else."""
    fused = state.get("fused")
    reasons = state.get("reasons", [])
    by_class = state["knowledge"].get("by_class", {})
    relevant = [f["label"] for f in (fused or {}).get("findings", []) if f["above_threshold"]]
    relevant += [r["label"] for r in reasons if r.get("label") and r["label"] not in relevant]
    text = state["text_result"]
    return {
        "decision": state["decision"],
        "reasons": [{k: r[k] for k in ("code", "severity", "label", "message")} for r in reasons],
        "findings": [{k: f[k] for k in ("label", "p_image", "s_text", "p_fused", "threshold", "above_threshold")}
                     | {"conflict": f["conflict"]["message"] if f["conflict"] else None}
                     for f in (fused or {}).get("findings", [])],
        "image_error": state["image_result"].get("error"),
        "heatmaps_for": sorted(state["image_result"].get("heatmaps", {})),
        "clinical_text": {"analyzed_text": text["analyzed_text"], "history_used": text["history_used"],
                          "error": text.get("error"),
                          "entities": [{k: e[k] for k in ("text", "type", "negated")} for e in text["entities"]]},
        "icd10": {lab: by_class[lab]["icd10"] for lab in relevant if lab in by_class},
        "guidelines": {lab: by_class[lab]["guideline"] for lab in relevant
                       if lab in by_class and by_class[lab].get("guideline")},
        "references": [r | {"about": lab} for lab in relevant if lab in by_class for r in by_class[lab]["refs"]],
        "names": {f["label"]: clinical_name(f["label"]) for f in (fused or {}).get("findings", [])},
    }


class GroundingError(ValueError):
    """The LLM output broke a grounding rule: the template is used instead."""


def ground(report: str, allowed_pmids: set[str]) -> tuple[str, list[str]]:
    """Guards applied to every LLM report. Returns (report, citations) or raises GroundingError."""
    report = report.strip()
    report = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", report).strip()       # stray code fences
    report = re.sub(r"PMID\s*[:#]?\s*(\d{1,9})", r"PMID: \1", report)          # one citation format
    pos = [report.find(h) for h in REPORT_SECTIONS]
    if -1 in pos or pos != sorted(pos):                                          # guard 1: structure
        raise GroundingError("missing or misordered headings")
    unknown = set(PMID_PATTERN.findall(report)) - allowed_pmids                  # guard 2: references
    if unknown:
        report = "\n".join(l for l in report.splitlines()
                           if not (set(PMID_PATTERN.findall(l)) & unknown))
    head, _, _ = report.partition(DISCLAIMER_H)                                   # guard 3: disclaimer
    report = f"{head.rstrip()}\n\n{DISCLAIMER_H}\n{DISCLAIMER}\n"
    cited = list(dict.fromkeys(PMID_PATTERN.findall(report)))
    return report, cited


def make_llm():
    """Groq client, or None when the LLM is not configured (tests replace this function)."""
    if os.environ.get("RADAGENT_EXPLAINER") == "template" or not os.environ.get("GROQ_API_KEY"):
        return None
    from groq import Groq
    return Groq(timeout=30)


def rate_limited(e: Exception) -> bool:
    return type(e).__name__ == "RateLimitError" or getattr(e, "status_code", None) == 429


def llm_report(state: dict, client, model: str | None = None) -> tuple[str, list[str]]:
    ev = evidence(state)
    r = client.chat.completions.create(
        model=model or os.environ.get("GROQ_MODEL") or DEFAULT_MODEL, temperature=0,
        messages=[{"role": "system", "content": LLM_SYSTEM},
                  {"role": "user", "content": json.dumps(ev, ensure_ascii=False)}])
    return ground(r.choices[0].message.content or "", {ref["pmid"] for ref in ev["references"]})


def _judge(state: dict, report: str, cited: list[str]) -> tuple[str, list[str], str]:
    """Gemini faithfulness judge (agents/judge.py). Never raises; keeps the report when unavailable."""
    from agents import judge
    try:
        client = judge.make_judge()
        if client is None:
            return report, cited, ""
        ev = evidence(state)
        new, note = judge.judge_report(report, ev, client, ground, {ref["pmid"] for ref in ev["references"]})
        if new is None:                                   # judge rejected most of it: deterministic template
            report, cited = build_template_report(state)
            return report, cited, note
        return new, list(dict.fromkeys(PMID_PATTERN.findall(new))), note
    except Exception as e:                               # noqa: BLE001 — the report stands without the judge
        return report, cited, f"Gemini judge unavailable ({judge.why(e)})"


def explainer(state: dict) -> dict:
    t0 = time.perf_counter()
    how, used_fallback = "template", None
    try:
        client = make_llm()
        if client is not None:
            fallback = os.environ.get("GROQ_FALLBACK_MODEL") or FALLBACK_MODEL
            try:
                try:
                    report, cited = llm_report(state, client)
                except Exception as e:                   # noqa: BLE001 — retried below or re-raised
                    if not rate_limited(e) or fallback == (os.environ.get("GROQ_MODEL") or DEFAULT_MODEL):
                        raise
                    report, cited = llm_report(state, client, fallback)
                    used_fallback = fallback
                how = "LLM"
            except Exception as e:                       # noqa: BLE001 — fall back to the template
                how = f"template (LLM fallback: {type(e).__name__})"
                report, cited = build_template_report(state)
        else:
            report, cited = build_template_report(state)
        note = ""
        if how == "LLM":                                  # independent check of the LLM's sentences
            report, cited, note = _judge(state, report, cited)
            if note.startswith("fallback"):
                how = "template (judge fallback)"
        msg = (f"Report written ({how}) — {len(cited)} reference(s) cited"
               + (f"; Groq model {used_fallback} (main model rate-limited)" if used_fallback else "")
               + (f"; {note}" if note else ""))
    except Exception as e:                               # noqa: BLE001 — AGENTS.md 6.1
        report, cited = _minimal_report(f"{type(e).__name__}: {e}"), []
        msg = f"FAILED — minimal report returned ({type(e).__name__})"
    return {"report_md": report, "citations": cited, "trace": [event("explainer", msg, t0, "groq" if how == "LLM" else None)]}
