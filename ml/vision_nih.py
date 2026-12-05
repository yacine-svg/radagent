"""Second-opinion image model: Ahmed's ResNet-18 fine-tuned on NIH ChestX-ray14 (5 classes).

It does NOT feed fusion, the critic or the report: its classes are not the contract's CLASSES
(no Cardiomegaly, and NIH "Infiltration" is not Indiana "Lung Opacity"). The app shows it in its own
tab, next to the main model, for comparison. Served by vision-server (classify_image_nih, gradcam_nih).

Weights: ml/artifacts/resnet18_5cls_best.pth (plain state_dict, torchvision resnet18 + 5-output fc),
best epoch 10, NIH val mean AUC 0.8006, NIH test mean AUC 0.754 (resnet18_5cls_summary.json).
Thresholds: F1-optimal on Ahmed's NIH validation split. On Indiana images they over-flag
(Infiltration, Nodule): read the probabilities, treat the flags as indicative only.

Preprocessing = Ahmed's training pipeline: grayscale, bilinear resize to 224x224, /255,
copied to 3 channels, ImageNet mean/std. No centre crop.
"""
from __future__ import annotations

import json
import pathlib
from functools import lru_cache

import numpy as np
from PIL import Image

ART = pathlib.Path(__file__).parent / "artifacts"
WEIGHTS = ART / "resnet18_5cls_best.pth"
NAME = "resnet18-nih (Ahmed)"

# Output order of the trained network: fixed by the weights file, never edit.
NIH_CLASSES = ["Infiltration", "Effusion", "Atelectasis", "Nodule", "Mass"]
THR = json.loads((ART / "nih_resnet18_thresholds.json").read_text())["image"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


@lru_cache(maxsize=1)
def _model():
    """Loaded on first use only, so the main app does not pay for it unless the tab is opened."""
    import torch
    import torch.nn as nn
    import torchvision
    from pytorch_grad_cam import GradCAM

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, len(NIH_CLASSES))
    m.load_state_dict(torch.load(WEIGHTS, map_location=dev))
    m = m.to(dev).eval()
    return m, GradCAM(model=m, target_layers=[m.layer4[-1]]), dev


def _image(path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("L").resize((224, 224), Image.BILINEAR)   # as in training (Cell 4)


def _tensor(img: Image.Image, dev):
    import torch
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)[None, None]   # [1,1,224,224]
    x = x.expand(-1, 3, -1, -1)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return ((x - mean) / std).to(dev)


def predict_nih(path: str) -> dict:
    """{"findings": [{"label", "prob", "above_threshold"}] in NIH_CLASSES order, "model": str}"""
    import torch
    model, _, dev = _model()
    with torch.no_grad():
        p = torch.sigmoid(model(_tensor(_image(path), dev)))[0].cpu().numpy()
    findings = [{"label": c, "prob": round(float(p[i]), 4), "above_threshold": bool(p[i] >= THR[c])}
                for i, c in enumerate(NIH_CLASSES)]
    return {"findings": findings, "model": NAME}


def gradcam_nih(path: str, label: str, out_png: str) -> str:
    """Save a Grad-CAM overlay for one NIH class and return the file path."""
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    if label not in NIH_CLASSES:
        raise ValueError(f"unknown NIH class {label!r}; expected one of {NIH_CLASSES}")
    _, cam, dev = _model()
    img = _image(path)
    g = cam(input_tensor=_tensor(img, dev), targets=[ClassifierOutputTarget(NIH_CLASSES.index(label))])[0]
    base = np.asarray(img, dtype=np.float32) / 255
    overlay = show_cam_on_image(np.stack([base] * 3, -1), g, use_rgb=True)
    out = pathlib.Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(out)
    return str(out).replace("\\", "/")
