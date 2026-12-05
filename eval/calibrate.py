"""A5 — everything that is FITTED, on the validation split only (rule 5.3).

    python -m eval.calibrate

1. Image calibration (Platt) + image thresholds: scripts/fit_calibration.py (unchanged).
2. Fusion weight beta: grid 0, 0.25, ..., 3 on validation, maximising the macro AUC of the fused
   probability (ties -> the smaller beta). Fused thresholds: best F1 on the fused validation
   probabilities. Needs data/text_cache.json (python -m scripts.build_text_cache).
   Without the cache, beta is NOT tuned and nothing is written for it.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score

from eval.common import ART, RESULTS, calibrate, fused_probs, load_preds, text_cache, text_signals, write_json
from ml.labels import CLASSES
from scripts import fit_calibration

BETAS = [round(0.25 * k, 2) for k in range(13)]          # 0 .. 3


def best_f1_threshold(y, p) -> float:
    prec, rec, t = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return round(float(t[np.argmax(f1[:-1])]), 4)


def main():
    fit_calibration.main()                                   # 1. calibration.json + thresholds.json (image)

    val = load_preds("val")
    sig = text_signals(val, text_cache())
    if sig is None:
        print("\nbeta: NOT tuned — data/text_cache.json is missing or incomplete for validation.\n"
              "      Run `python -m scripts.build_text_cache` (needs GROQ_API_KEY), then this command again.")
        return

    p_img = {c: calibrate(c, val[f"{c}_score"].values) for c in CLASSES}
    grid = []
    for b in BETAS:
        aucs = {c: roc_auc_score(val[c], fused_probs(p_img[c], sig[c].values, b)) for c in CLASSES}
        grid.append({"beta": b, "macro_auc": float(np.mean(list(aucs.values()))), **aucs})
    best = max(grid, key=lambda g: (round(g["macro_auc"], 6), -g["beta"]))
    beta = best["beta"]

    thr = json.loads((ART / "thresholds.json").read_text())
    thr["fused"] = {c: best_f1_threshold(val[c].values, fused_probs(p_img[c], sig[c].values, beta)) for c in CLASSES}
    (ART / "thresholds.json").write_text(json.dumps(thr, indent=2) + "\n")
    (ART / "beta.json").write_text(json.dumps({"beta": beta}, indent=2) + "\n")
    write_json(RESULTS / "beta_grid_val.json", grid)

    print("\nbeta grid (validation, macro AUC of the fused probability):")
    for g in grid:
        print(f"  beta={g['beta']:<5} macro AUC={g['macro_auc']:.4f}" + ("   <- chosen" if g["beta"] == beta else ""))
    nonzero = {c: int((sig[c] != 0).sum()) for c in CLASSES}
    print(f"\ntext signals != 0 on validation: {nonzero}")
    print(f"wrote {ART / 'beta.json'} (beta={beta}) and fused thresholds in {ART / 'thresholds.json'}")
    if beta == 0:
        print("beta = 0: on validation the text does not improve the ranking. Report it as it is (rule 5.4).")


if __name__ == "__main__":
    main()
