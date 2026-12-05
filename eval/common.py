"""Shared helpers for the evaluation (A5/A6). Read-only on the artifacts: nothing here fits anything.

Inputs (all in git):
- data/preds_image.csv     raw DenseNet scores + labels + indication, val and test studies (one frontal image each)
- ml/artifacts/calibration.json, thresholds.json, beta.json   (fitted on validation by eval.calibrate)
- data/text_cache.json     {cleaned indication: TextResult}, built once by scripts.build_text_cache (Groq)

Rule 5.1: the only text used is the `indication` column.
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pandas as pd

from contracts import STATUS_TO_SIGNAL, fuse
from ml.labels import CLASSES
from ml.text_nlp import clean

ROOT = pathlib.Path(__file__).resolve().parent.parent
ART = ROOT / "ml" / "artifacts"
PREDS = ROOT / "data" / "preds_image.csv"
TEXT_CACHE = ROOT / "data" / "text_cache.json"
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"
SEED = 42


def load_preds(split: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(PREDS)
    df["indication"] = df["indication"].fillna("")
    df["clean_text"] = df["indication"].map(clean)
    return df if split is None else df[df.split == split].reset_index(drop=True)


def calibration() -> dict:
    return json.loads((ART / "calibration.json").read_text())


def calibrate(label: str, raw: np.ndarray, cal: dict | None = None) -> np.ndarray:
    """Platt scaling, same formula as ml/vision.py::_calibrate: sigmoid(a * logit(raw) + b)."""
    cal = cal or calibration()
    r = np.clip(np.asarray(raw, dtype=float), 1e-4, 1 - 1e-4)
    z = cal[label]["a"] * np.log(r / (1 - r)) + cal[label]["b"]
    return 1 / (1 + np.exp(-z))


def thresholds() -> dict:
    return json.loads((ART / "thresholds.json").read_text())


def beta() -> float | None:
    f = ART / "beta.json"
    return float(json.loads(f.read_text())["beta"]) if f.exists() else None


def text_cache() -> dict:
    return json.loads(TEXT_CACHE.read_text(encoding="utf-8")) if TEXT_CACHE.exists() else {}


def text_signals(df: pd.DataFrame, cache: dict) -> pd.DataFrame | None:
    """-1/0/+1 per class for each row, from the cache. None if any non-empty text is missing from it.
    A cached analysis that failed (error set) counts as 0 everywhere, like fusion does (contract §8)."""
    rows = []
    for t in df["clean_text"]:
        if not t:
            rows.append({c: 0 for c in CLASSES})
            continue
        r = cache.get(t)
        if r is None:
            return None
        rows.append({c: 0 if r.get("error") else STATUS_TO_SIGNAL[r["suspected"][c]] for c in CLASSES})
    return pd.DataFrame(rows)


def fused_probs(p_image: np.ndarray, s_text: np.ndarray, b: float) -> np.ndarray:
    """The contract's fuse(), applied element-wise (rule 3.4: never re-implemented)."""
    return np.array([fuse(float(p), int(s), b) for p, s in zip(p_image, s_text)])


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error, equal-width bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def write_json(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=lambda x: None if
                               (isinstance(x, float) and math.isnan(x)) else x) + "\n", encoding="utf-8")
