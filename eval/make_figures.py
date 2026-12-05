"""A6 — report figures from the evaluation outputs (no fitting). Run after eval.run_eval.

    python -m eval.make_figures

Writes report/figures/*.png at 300 dpi:
  fig_class_distribution.png   positives per class in train / val / test (data/splits.csv)
  fig_auc_test.png             test AUC per class with 95% bootstrap CI (+ fused if available)
  fig_roc_test.png             ROC curves, one panel per class
  fig_confusion_test.png       2x2 confusion matrix per class at the saved threshold
  fig_reliability_test.png     reliability diagram, raw vs calibrated scores
  fig_ablation.png             macro AUC: image only / text only / fused (only with the text cache)
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from eval.common import FIGURES, RESULTS, ROOT, calibrate, load_preds  # noqa: E402
from ml.labels import CLASSES  # noqa: E402

# Validated categorical palette (fixed order) + recessive inks
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DPI = 300

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 10})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIGURES / name)


def class_distribution():
    s = pd.read_csv(ROOT / "data" / "splits.csv")
    splits = ["train", "val", "test"]
    counts = s.groupby("split")[CLASSES].sum().loc[splits]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x, w = np.arange(len(CLASSES)), 0.26
    for k, sp in enumerate(splits):
        bars = ax.bar(x + (k - 1) * w, counts.loc[sp].values, w - 0.02, color=SERIES[k],
                      label=f"{sp} ({(s.split == sp).sum()} studies)")
        ax.bar_label(bars, fontsize=7, color=INK, padding=1)
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("positive studies")
    ax.set_title("Positive studies per class and split (Indiana, frontal)", loc="left")
    ax.set_ylim(0, counts.values.max() * 1.18)
    ax.legend(loc="upper left", fontsize=7, ncol=3)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_class_distribution.png")


def auc_bars(metrics):
    pc = pd.DataFrame(metrics["per_class"])
    fused = "AUC_fused" in pc
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(pc))
    w = 0.38 if fused else 0.55
    err = np.vstack([pc.AUC - pc.AUC_CI_low, pc.AUC_CI_high - pc.AUC])
    b1 = ax.bar(x - (w / 2 if fused else 0), pc.AUC, w - 0.03, color=SERIES[0], label="image only",
                yerr=err, capsize=3, error_kw={"ecolor": INK2, "elinewidth": 0.8})
    ax.bar_label(b1, fmt="%.3f", fontsize=7, color=INK, padding=6)
    if fused:
        b2 = ax.bar(x + w / 2, pc.AUC_fused, w - 0.03, color=SERIES[1], label="image + text (fused)")
        ax.bar_label(b2, fmt="%.3f", fontsize=7, color=INK, padding=2)
        ax.legend(loc="lower right", fontsize=7)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.text(len(pc) - 0.5, 0.505, "chance", fontsize=7, color=INK2, ha="right", va="bottom")
    ax.set_xticks(x, pc["class"])
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("ROC-AUC (test)")
    ax.set_title(f"Test AUC per class, 95% bootstrap CI (n = {metrics['run']['studies']} studies)", loc="left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_auc_test.png")


def roc_panels(cases, metrics):
    pc = {r["class"]: r for r in metrics["per_class"]}
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(9.6, 2.7), sharey=True)
    for ax, c, col in zip(axes, CLASSES, SERIES):
        y = cases[f"{c}_y"]
        fpr, tpr, _ = roc_curve(y, cases[f"{c}_p_image"])
        ax.plot(fpr, tpr, color=col, lw=2, label=f"image {pc[c]['AUC']:.3f}")
        if "AUC_fused" in pc[c]:
            f2, t2, _ = roc_curve(y, cases[f"{c}_p_fused"])
            ax.plot(f2, t2, color=INK, lw=1.2, ls="--", label=f"fused {pc[c]['AUC_fused']:.3f}")
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=":")
        ax.set_title(f"{c}\n({int(y.sum())} positives)", loc="left", fontsize=9)
        ax.set_xlabel("false positive rate")
        ax.legend(loc="lower right", fontsize=7)
        ax.set_aspect("equal")
    axes[0].set_ylabel("true positive rate")
    save(fig, "fig_roc_test.png")


def confusion(metrics):
    pc = metrics["per_class"]
    fig, axes = plt.subplots(1, len(pc), figsize=(9.6, 2.6), gridspec_kw={"wspace": 0.35})
    for k, (ax, r) in enumerate(zip(axes, pc)):
        m = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        ax.imshow(m, cmap="Blues", vmin=0, vmax=m.max() * 1.6)
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, v, ha="center", va="center", fontsize=10, color=INK)
        ax.set_xticks([0, 1], ["pred −", "pred +"])
        ax.set_yticks([0, 1], ["true −", "true +"] if k == 0 else ["", ""])
        ax.grid(False)
        ax.set_title(f"{r['class']}\nthr {r['threshold']:.3f} · sens {r['sensitivity']:.2f} · spec {r['specificity']:.2f}",
                     loc="left", fontsize=8)
    save(fig, "fig_confusion_test.png")


def reliability(test):
    bins = np.linspace(0, 1, 11)
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(9.6, 2.8), sharey=True)
    for ax, c in zip(axes, CLASSES):
        y = test[c].values
        for p, col, name in ((test[f"{c}_score"].values, SERIES[1], "raw"),
                             (calibrate(c, test[f"{c}_score"].values), SERIES[0], "calibrated")):
            idx = np.minimum((p * 10).astype(int), 9)
            xs, ys = [], []
            for b in range(10):
                m = idx == b
                if m.sum() >= 5:                                 # skip near-empty bins
                    xs.append(p[m].mean()); ys.append(y[m].mean())
            ax.plot(xs, ys, "o-", color=col, lw=2, ms=5, label=name, mec="white", mew=1)
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=":")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(c, loc="left", fontsize=9)
        ax.set_xlabel("predicted probability")
        ax.set_aspect("equal")
    axes[0].set_ylabel("observed frequency")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("Reliability on the test split (bins with ≥ 5 studies)", x=0.01, ha="left", fontweight="bold", fontsize=10)
    save(fig, "fig_reliability_test.png")


def ablation(metrics):
    ab = pd.DataFrame(metrics["ablation"])
    if "AUC_fused" not in ab:
        print("fig_ablation.png skipped: no text cache yet (run scripts.build_text_cache, eval.calibrate, eval.run_eval)")
        return
    names = ["image only", "text only", "fused"]
    vals = [ab.AUC_image.mean(), ab.AUC_text.mean(), ab.AUC_fused.mean()]
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    bars = ax.bar(names, vals, 0.55, color=SERIES[:3])
    ax.bar_label(bars, fmt="%.3f", fontsize=8, color=INK, padding=2)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("macro ROC-AUC (test)")
    ax.set_title(f"Ablation, beta = {metrics['run']['beta']}", loc="left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_ablation.png")


def main():
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    cases = pd.read_csv(RESULTS / "test_cases.csv")
    test = load_preds("test")
    class_distribution()
    auc_bars(metrics)
    roc_panels(cases, metrics)
    confusion(metrics)
    reliability(test)
    ablation(metrics)


if __name__ == "__main__":
    main()
