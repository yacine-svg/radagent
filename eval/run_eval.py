"""A6 — final evaluation on the TEST split. Fits nothing: it only reads the frozen artifacts.

    python -m eval.run_eval

Writes
- results/metrics.csv     one row per class: AUC (95% bootstrap CI), AP, ECE, and
                          sensitivity / specificity / PPV / F1 at the saved threshold
- results/metrics.json    the same + ablation + system-level numbers + run settings
- results/ablation.md     image only vs text only vs fused (needs data/text_cache.json)
- results/test_cases.csv  per study: calibrated image prob, text signal, fused prob, decision
System-level numbers run every test study through the app's own fusion and critic nodes
(agents/fusion.py, agents/critic.py), so the abstention rate is exactly what the app would do.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from agents.common import empty_text_result
from agents.critic import critic
from agents.fusion import fusion
from eval.common import (RESULTS, SEED, beta, calibrate, ece, fused_probs, load_preds, text_cache,
                         text_signals, thresholds, write_json)
from ml.labels import CLASSES

N_BOOT = 2000


def auc_ci(y, p, rng):
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def at_threshold(y, p, t):
    yh = np.asarray(p) >= t
    y = np.asarray(y).astype(bool)
    tp, fp, fn, tn = int((yh & y).sum()), int((yh & ~y).sum()), int((~yh & y).sum()), int((~yh & ~y).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "sensitivity": sens, "specificity": spec, "PPV": ppv, "F1": f1}


def system_run(test, p_img, sig, has_cache):
    """Each test study through the real fusion + critic nodes."""
    cache = text_cache()
    rows = []
    for i, r in test.iterrows():
        image_result = {"findings": [{"label": c, "prob": round(float(p_img[c][i]), 4),
                                      "above_threshold": False} for c in CLASSES],
                        "model": "eval", "heatmaps": {}, "error": None}
        has_text = bool(r.clean_text) and has_cache
        text_result = cache[r.clean_text] if has_text else empty_text_result()
        state = {"image_result": image_result, "text_result": text_result,
                 "knowledge": {"by_class": {}, "error": None}, "patient": None,
                 "flags": {"has_text": has_text, "has_patient": False, "errors": []}}
        state["fused"] = fusion(state)["fused"]
        out = critic(state)
        row = {"uid": r.uid, "decision": out["decision"],
               "reasons": ";".join(sorted({x["code"] for x in out["reasons"]}))}
        for f in state["fused"]["findings"]:
            c = f["label"]
            row |= {f"{c}_y": int(r[c]), f"{c}_p_image": f["p_image"], f"{c}_s_text": f["s_text"],
                    f"{c}_p_fused": f["p_fused"], f"{c}_flag": int(f["above_threshold"]),
                    f"{c}_conflict": f["conflict"]["type"] if f["conflict"] else ""}
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    test, val = load_preds("test"), load_preds("val")
    thr, b = thresholds(), beta()
    sig = text_signals(test, text_cache())
    has_text = sig is not None
    if has_text and b is None:
        raise SystemExit("text cache found but beta.json missing: run `python -m eval.calibrate` first.")

    p_img = {c: calibrate(c, test[f"{c}_score"].values) for c in CLASSES}
    per_class, ablation = [], []
    for c in CLASSES:
        y, raw, p = test[c].values, test[f"{c}_score"].values, p_img[c]
        lo, hi = auc_ci(y, p, rng)
        row = {"class": c, "positives": int(y.sum()), "n": len(y), "prevalence": float(y.mean()),
               "AUC": float(roc_auc_score(y, p)), "AUC_CI_low": lo, "AUC_CI_high": hi,
               "AP": float(average_precision_score(y, p)),
               "ECE_raw": ece(y, raw), "ECE_calibrated": ece(y, p),
               "threshold": thr["image"][c], **at_threshold(y, p, thr["image"][c])}
        ab = {"class": c, "AUC_image": row["AUC"]}
        if has_text:
            s = sig[c].values
            pf = fused_probs(p, s, b)
            ab |= {"AUC_text": float(roc_auc_score(y, s)) if len(set(s)) > 1 else 0.5,
                   "AUC_fused": float(roc_auc_score(y, pf)),
                   "text_nonzero": int((s != 0).sum()),
                   "F1_image": row["F1"], "F1_fused": at_threshold(y, pf, thr["fused"][c])["F1"]}
            row |= {"AUC_fused": ab["AUC_fused"], "fused_threshold": thr["fused"][c],
                    **{f"fused_{k}": v for k, v in at_threshold(y, pf, thr["fused"][c]).items()}}
        per_class.append(row)
        ablation.append(ab)

    # classes scored by the model but dropped from ml/labels.py (cut rule): validation AUC, for the report
    dropped = {}
    for col in val.columns:
        if col.endswith("_score") and col[:-6] not in CLASSES and col[:-6] in val.columns:
            name = col[:-6]
            dropped[name] = {"val_AUC": float(roc_auc_score(val[name], val[col])), "val_positives": int(val[name].sum())}

    cases = system_run(test, p_img, sig, has_text)
    ok = cases.decision == "ok"
    acc = lambda m: float(np.mean([(cases.loc[m, f"{c}_flag"] == cases.loc[m, f"{c}_y"]).mean() for c in CLASSES])) if m.any() else float("nan")
    exact = lambda m: float((np.all([cases.loc[m, f"{c}_flag"] == cases.loc[m, f"{c}_y"] for c in CLASSES], axis=0)).mean()) if m.any() else float("nan")
    system = {"studies": len(cases), "abstained": int((~ok).sum()), "abstention_rate": float((~ok).mean()),
              "per_label_accuracy_answered": acc(ok), "per_label_accuracy_abstained": acc(~ok),
              "exact_match_answered": exact(ok),
              # honest reference: always answering "no finding" (findings are rare, so accuracy is inflated)
              "per_label_accuracy_all_negative_baseline": float(np.mean([1 - test[c].mean() for c in CLASSES])),
              "reasons": cases.reasons.str.split(";").explode().replace("", np.nan).dropna().value_counts().to_dict(),
              "conflicts": int(sum((cases[f"{c}_conflict"] != "").sum() for c in CLASSES))}

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(per_class).round(4).to_csv(RESULTS / "metrics.csv", index=False)
    cases.to_csv(RESULTS / "test_cases.csv", index=False)
    macro = {k: float(np.mean([r[k] for r in per_class])) for k in ("AUC", "AP", "F1", "sensitivity", "specificity")}
    write_json(RESULTS / "metrics.json", {
        "run": {"date": dt.date.today().isoformat(), "split": "test", "studies": len(test), "seed": SEED,
                "bootstrap": N_BOOT, "beta": b, "text_cache": has_text, "classes": CLASSES},
        "macro": macro, "per_class": per_class, "ablation": ablation, "system": system, "dropped_classes": dropped})

    lines = ["# Ablation on the test split", "",
             f"Test studies: {len(test)} · seed {SEED} · fusion weight beta = {b if b is not None else 'not tuned'}", ""]
    if has_text:
        lines += ["| Class | AUC image only | AUC text only | AUC fused | text signals ≠ 0 | F1 image | F1 fused |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {a['class']} | {a['AUC_image']:.3f} | {a['AUC_text']:.3f} | {a['AUC_fused']:.3f} | "
                  f"{a['text_nonzero']} | {a['F1_image']:.3f} | {a['F1_fused']:.3f} |" for a in ablation]
        m = {k: np.mean([a[k] for a in ablation]) for k in ("AUC_image", "AUC_text", "AUC_fused", "F1_image", "F1_fused")}
        lines += [f"| **Macro** | **{m['AUC_image']:.3f}** | **{m['AUC_text']:.3f}** | **{m['AUC_fused']:.3f}** | | "
                  f"**{m['F1_image']:.3f}** | **{m['F1_fused']:.3f}** |"]
    else:
        lines += ["Text-only and fused columns are not available yet: data/text_cache.json is missing.",
                  "Run `python -m scripts.build_text_cache`, `python -m eval.calibrate`, then this command again.", "",
                  "| Class | AUC image only (95% CI) |", "|---|---|"]
        lines += [f"| {r['class']} | {r['AUC']:.3f} ({r['AUC_CI_low']:.3f}–{r['AUC_CI_high']:.3f}) |" for r in per_class]
    lines += ["", f"System (fusion + critic on every test study): abstention {system['abstention_rate']:.1%} "
                  f"({system['abstained']}/{system['studies']}); per-label accuracy on answered studies "
                  f"{system['per_label_accuracy_answered']:.3f}."]
    (RESULTS / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(pd.DataFrame(per_class)[["class", "positives", "AUC", "AUC_CI_low", "AUC_CI_high", "AP", "ECE_raw",
                                   "ECE_calibrated", "threshold", "sensitivity", "specificity", "F1"]].round(3).to_string(index=False))
    print(f"\nmacro: {({k: round(v, 3) for k, v in macro.items()})}")
    print(f"system: abstention {system['abstention_rate']:.1%}, accuracy answered {system['per_label_accuracy_answered']:.3f}")
    print(f"dropped classes (validation): {dropped}")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
