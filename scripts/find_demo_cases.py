"""Find demo candidates in the TEST split (plan §6: not cases we tuned on).

    python -m scripts.find_demo_cases

Uses results/test_cases.csv (eval.run_eval) and the indication text. Without the text cache, the
text side is a keyword pre-filter only; with it, the LLM signals the app will actually see are used.
Writes results/demo_candidates.md. Copy the chosen PNGs from the Indiana dataset into data/demo/.
"""
from __future__ import annotations

import re

import pandas as pd

from eval.common import RESULTS, load_preds, text_cache
from ml.labels import CLASSES

NEG = re.compile(r"\b(?:no|without|rule out|r/o|negative for)\b", re.I)


def main():
    cases = pd.read_csv(RESULTS / "test_cases.csv")
    test = load_preds("test")[["uid", "filename", "indication", "clean_text"]]
    df = cases.merge(test, on="uid")
    cache = text_cache()
    lines = ["# Demo candidates (test split)", "",
             "Probabilities are the calibrated image probabilities. Check each one in the app before choosing.", ""]

    def show(title, rows, label):
        lines.extend([f"## {title}", "", "| study | file | label | p_image | truth | indication |", "|---|---|---|---|---|---|"])
        for _, r in rows.head(5).iterrows():
            lines.append(f"| {r.uid} | {r.filename} | {label} | {r[f'{label}_p_image']:.2f} | {int(r[f'{label}_y'])} | "
                         f"{r.indication[:90].replace('|', '/')} |")
        lines.append("")

    for c in CLASSES:                                         # agreement: image confident, label true, text mentions it
        words = c.lower().split()[0][:6]
        hit = df[(df[f"{c}_y"] == 1) & (df[f"{c}_p_image"] >= 0.5)]
        mention = hit[hit.indication.str.lower().str.contains(words) |
                      (hit.indication.str.contains(r"CHF|heart failure", case=False) if c == CLASSES[0] else False)]
        show(f"Agreement candidates — {c}", mention if len(mention) else hit.sort_values(f"{c}_p_image", ascending=False), c)

    for c in CLASSES:                                         # conflict: image high, text negates
        if cache:
            neg = df[[cache.get(t, {}).get("suspected", {}).get(c) == "negated" for t in df.clean_text]]
        else:
            neg = df[df.indication.str.contains(NEG) & df.indication.str.lower().str.contains(c.lower().split()[0][:6])]
        show(f"Conflict candidates — {c} (image high, text says no)", neg.sort_values(f"{c}_p_image", ascending=False), c)

    unsure = df[df.decision == "abstain"]
    if unsure.empty:                                          # closest to the uncertain band on every class
        unsure = df.assign(d=df[[f"{c}_p_image" for c in CLASSES]].sub(0.5).abs().max(axis=1)).sort_values("d")
    show("Abstention candidates (all findings near the uncertain band)", unsure, CLASSES[0])
    (RESULTS / "demo_candidates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", RESULTS / "demo_candidates.md")


if __name__ == "__main__":
    main()
