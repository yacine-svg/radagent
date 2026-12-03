import json
from groq import Groq

CLASSES = ["Infiltration", "Effusion", "Atelectasis", "Nodule", "Mass"]

SYSTEM_PROMPT = """You are a careful medical NLP assistant specializing in chest X-ray indications.
You receive only the short clinical indication.
For each of these five findings decide a signal:
- +1  if the text indicates the finding is present, known, suspected, or being specifically evaluated/followed
- -1  if the text clearly rules the finding out or says it is absent
- 0   if the text does not mention or imply it

Findings:
- Infiltration (includes pneumonia, infiltrate, airspace disease, consolidation)
- Effusion (pleural effusion)
- Atelectasis
- Nodule (includes lung nodule, pulmonary nodule)
- Mass

Return ONLY valid JSON in this exact shape:
{
  "Infiltration": {"signal": 0, "evidence": []},
  "Effusion": {"signal": 0, "evidence": []},
  "Atelectasis": {"signal": 0, "evidence": []},
  "Nodule": {"signal": 0, "evidence": []},
  "Mass": {"signal": 0, "evidence": []}
}"""

def analyze_text(indication: str, client: Groq, model: str = "openai/gpt-oss-20b") -> dict:
    """Official Text Agent for Person B."""
    empty = {c: {"signal": 0, "evidence": []} for c in CLASSES}
    if not indication or not str(indication).strip():
        return {**empty, "text_present": False}

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Indication: {indication}"}
            ],
            temperature=0.0,
            max_tokens=400,
            response_format={"type": "json_object"}
        )
        result = json.loads(response.choices[0].message.content)
        cleaned = {"text_present": True}
        for c in CLASSES:
            item = result.get(c, {})
            signal = item.get("signal", 0)
            if signal not in (-1, 0, 1):
                signal = 0
            evidence = item.get("evidence", [])
            if not isinstance(evidence, list):
                evidence = []
            cleaned[c] = {"signal": int(signal), "evidence": evidence}
        return cleaned
    except Exception:
        return {**empty, "text_present": True, "error": True}
