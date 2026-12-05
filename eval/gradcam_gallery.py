"""A6 — Grad-CAM gallery for the report: 4 confident correct test cases and 2 failures.

    python -m eval.gradcam_gallery --images /kaggle/input/chest-xrays-indiana-university/images/images_normalized

Needs the Indiana PNGs (not in git, rule 6.4) and torch + grad-cam (ml/vision.py).
Cases are chosen from results/test_cases.csv (written by eval.run_eval), one class each, no re-tuning:
- correct: the highest-probability true positive of each class (up to 4)
- failures: the most confident false positive and the lowest-scored false negative, over all classes
Writes report/figures/fig_gradcam_gallery.png and results/gradcam_cases.csv.
"""
from __future__ import annotations

import argparse
import pathlib
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from eval.common import FIGURES, RESULTS, load_preds  # noqa: E402
from ml.labels import CLASSES  # noqa: E402


def pick(cases: pd.DataFrame) -> list[dict]:
    out = []
    for c in CLASSES:
        tp = cases[(cases[f"{c}_y"] == 1) & (cases[f"{c}_flag"] == 1)]
        if len(tp):
            r = tp.loc[tp[f"{c}_p_image"].idxmax()]
            out.append({"uid": r.uid, "label": c, "p": r[f"{c}_p_image"], "kind": "true positive"})
    fps = [(cases.loc[cases[(cases[f"{c}_y"] == 0)][f"{c}_p_image"].idxmax()], c) for c in CLASSES]
    r, c = max(fps, key=lambda t: t[0][f"{t[1]}_p_image"])
    out.append({"uid": r.uid, "label": c, "p": r[f"{c}_p_image"], "kind": "false positive"})
    fns = [(cases.loc[cases[(cases[f"{c}_y"] == 1)][f"{c}_p_image"].idxmin()], c) for c in CLASSES]
    r, c = min(fns, key=lambda t: t[0][f"{t[1]}_p_image"])
    out.append({"uid": r.uid, "label": c, "p": r[f"{c}_p_image"], "kind": "missed (false negative)"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with the Indiana PNGs (images_normalized)")
    args = ap.parse_args()
    from ml import vision                                     # loads the DenseNet once

    cases = pd.read_csv(RESULTS / "test_cases.csv")
    files = load_preds("test").set_index("uid")["filename"]
    chosen = pick(cases)
    fig, axes = plt.subplots(1, len(chosen), figsize=(2.6 * len(chosen), 3.1))
    with tempfile.TemporaryDirectory() as tmp:
        for ax, ch in zip(axes, chosen):
            img = pathlib.Path(args.images) / files[ch["uid"]]
            out = vision.gradcam(str(img), ch["label"], f"{tmp}/{ch['uid']}_{ch['label']}.png")
            ax.imshow(Image.open(out))
            ax.set_title(f"{ch['label']} · {ch['kind']}\np = {ch['p']:.2f} · study {ch['uid']}", fontsize=8, loc="left")
            ax.axis("off")
            ch["filename"] = files[ch["uid"]]
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig_gradcam_gallery.png", dpi=300, bbox_inches="tight", facecolor="white")
    pd.DataFrame(chosen).to_csv(RESULTS / "gradcam_cases.csv", index=False)
    print("wrote", FIGURES / "fig_gradcam_gallery.png", "and", RESULTS / "gradcam_cases.csv")


if __name__ == "__main__":
    main()
