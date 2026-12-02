"""Fit calibration + thresholds for the image model on VALIDATION only.  Run: python -m scripts.fit_calibration

Writes ml/artifacts/calibration.json and ml/artifacts/thresholds.json (contracts.md §13).

Why Platt scaling and not isotonic regression: validation has only 20-77 positive studies per class.
Isotonic regression then gives 8-14 jumpy steps (it over-fits); Platt fits 2 numbers per class,
p = sigmoid(a * logit(raw) + b), and its reliability table below shows predicted ≈ observed.
Thresholds: the one with the best F1 on calibrated validation scores. "fused" thresholds are the same
values until beta is tuned with the text model (A5).
"""
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

from ml.labels import CLASSES

ROOT = pathlib.Path(__file__).resolve().parent.parent
ART = ROOT / "ml" / "artifacts"


def logit(s):
    s = np.clip(s, 1e-4, 1 - 1e-4)
    return np.log(s / (1 - s))


def main():
    v = pd.read_csv(ROOT / "data" / "preds_image.csv")
    v = v[v.split == "val"]
    cal, thr = {}, {}
    for c in CLASSES:
        y, x = v[c].values, logit(v[f"{c}_score"].values)
        lr = LogisticRegression(C=1e4).fit(x[:, None], y)
        a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        p = 1 / (1 + np.exp(-(a * x + b)))
        prec, rec, t = precision_recall_curve(y, p)
        f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
        cal[c] = {"a": round(a, 6), "b": round(b, 6)}
        thr[c] = round(float(t[np.argmax(f1[:-1])]), 4)
        bins = pd.cut(p, [0, .1, .3, .6, 1], include_lowest=True)
        rel = (pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True)
               .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")).round(3))
        print(f"\n{c}: a={a:.3f} b={b:.3f} threshold={thr[c]} positives={int(y.sum())}\n{rel.to_string()}")
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
    (ART / "thresholds.json").write_text(json.dumps({"image": thr, "fused": thr}, indent=2) + "\n")
    print(f"\nwrote {ART / 'calibration.json'} and {ART / 'thresholds.json'}")


if __name__ == "__main__":
    main()
