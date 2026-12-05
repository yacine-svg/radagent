"""Run the LLM text agent ONCE on every validation and test indication and cache the results.

    python -m scripts.build_text_cache            # needs GROQ_API_KEY (and GROQ_MODEL) in .env or the environment

Writes data/text_cache.json = {cleaned indication: TextResult} (contracts.md §13).
- Rule 5.1: input is the `indication` column only.
- Resumable: entries already cached without error are skipped, so you can stop and re-run.
- Batches of 25 texts per call (same rules and checks as the app's text agent, see ml.text_nlp.analyze_batch):
  one call per text would need ~700K tokens, over Groq's free daily limit (200K tokens per model).
- Rate limits: a failed call is retried with back-off; entries that still fail are saved with
  their error and retried on the next run.
The evaluation (eval.calibrate, eval.run_eval) and the app's text agent read this cache, so the
numbers in the report and the demo use exactly the same text analyses.
"""
from __future__ import annotations

import json
import os
import time

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from eval.common import TEXT_CACHE, load_preds
from ml.text_nlp import analyze_batch

BATCH = 25               # indications per call: Groq free tier = 8K tokens/min, 200K tokens/day per model
PAUSE_S = 25             # between calls, to stay under the tokens-per-minute limit
RETRIES = 4


def main():
    if not os.environ.get("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is not set (put it in .env).")
    df = load_preds()
    texts = sorted({t for t in df["clean_text"] if t})
    cache = json.loads(TEXT_CACHE.read_text(encoding="utf-8")) if TEXT_CACHE.exists() else {}
    todo = [t for t in texts if t not in cache or cache[t].get("error")]
    print(f"{len(texts)} unique indications (val + test), {len(texts) - len(todo)} already cached, {len(todo)} to do")

    failed = 0
    batches = [todo[k:k + BATCH] for k in range(0, len(todo), BATCH)]
    for n, batch in enumerate(batches, 1):
        for attempt in range(RETRIES):
            results = analyze_batch(batch)
            if not all(r.get("error") for r in results):
                break
            print(f"  batch {n}: {results[0]['error'][:120]} — retrying")
            time.sleep(30 * (attempt + 1))                       # rate limit: wait 30, 60, 90 s
        for t, r in zip(batch, results):
            cache[t] = r
        failed += sum(bool(r.get("error")) for r in results)
        TEXT_CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  batch {n}/{len(batches)} done ({min(n * BATCH, len(todo))}/{len(todo)} texts), {failed} failed so far")
        if n < len(batches):
            time.sleep(PAUSE_S)

    TEXT_CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {TEXT_CACHE} ({len(cache)} entries, {failed} with an error)")
    if failed:
        print("Re-run the same command to retry the failed ones.")


if __name__ == "__main__":
    main()
