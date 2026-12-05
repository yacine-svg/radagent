"""Image model for RadAgent: DenseNet-121 fine-tuned on Indiana (frontal). Imported by the vision-server.

Trained in notebooks/RadAgent_Indiana_finetune.ipynb (ImageNet weights, 60/20/20 split by uid, model
selected on validation). The weights are not in git: they are downloaded once from the GitHub Release
`indiana-model-v1` into ml/artifacts/. Calibration (Platt) and thresholds come from validation only
(scripts/fit_calibration.py).

Public interface (contracts.md §4): predict(path) -> VisionPrediction dict, gradcam(path, label, out_png) -> str.
"""
import json
import math
import pathlib
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms as T
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from ml.labels import CLASSES

ART = pathlib.Path(__file__).parent / "artifacts"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NAME = "densenet121-indiana-ft"
WEIGHTS = ART / "densenet121_indiana.pt"
WEIGHTS_URL = "https://github.com/yacine-svg/radagent/releases/download/indiana-model-v1/densenet121_indiana.pt"

# Output order of the trained network: fixed by the weights file, never edit. When a class is dropped
# from ml/labels.py (cut rule), the network keeps its 5 outputs and we just stop reporting that one.
MODEL_CLASSES = ["Cardiomegaly", "Effusion", "Atelectasis", "Lung Opacity", "Nodule"]


def _weights() -> pathlib.Path:
    if not WEIGHTS.exists():
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        tmp = WEIGHTS.with_suffix(".part")
        urllib.request.urlretrieve(WEIGHTS_URL, tmp)          # ~28 MB, once
        tmp.rename(WEIGHTS)
    return WEIGHTS


MODEL = torchvision.models.densenet121(weights=None)
MODEL.classifier = nn.Linear(MODEL.classifier.in_features, len(MODEL_CLASSES))
MODEL.load_state_dict(torch.load(_weights(), map_location=DEV))
MODEL = MODEL.to(DEV).eval()
CAM = GradCAM(model=MODEL, target_layers=[MODEL.features[-1]])

# Same preprocessing as training (notebook section 3, eval_tf): 256x256 resize, 224 centre crop
RESIZE, CROP = T.Resize((256, 256)), T.CenterCrop(224)
NORM = T.Compose([T.Grayscale(3), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

# Validation-fitted calibration and thresholds. Missing files -> raw scores and threshold 0.5.
_cal = ART / "calibration.json"
CAL = json.loads(_cal.read_text()) if _cal.exists() else None
_thr = ART / "thresholds.json"
THR = json.loads(_thr.read_text())["image"] if _thr.exists() else {c: 0.5 for c in CLASSES}


def _calibrate(label: str, raw: float) -> float:
    if not CAL:
        return raw
    r = min(max(raw, 1e-4), 1 - 1e-4)
    z = CAL[label]["a"] * math.log(r / (1 - r)) + CAL[label]["b"]
    return 1 / (1 + math.exp(-z))


def _image(path):
    return CROP(RESIZE(Image.open(path).convert("L")))       # 224x224 grayscale, as in training


@torch.no_grad()
def raw_scores(path):
    out = torch.sigmoid(MODEL(NORM(_image(path))[None].to(DEV)))[0].cpu().numpy()
    return {c: float(out[MODEL_CLASSES.index(c)]) for c in CLASSES}


def predict(path):
    """Contract output: {"findings": [{"label", "prob", "above_threshold"}], "model": str}"""
    raw = raw_scores(path)
    findings = []
    for c in CLASSES:
        p = round(_calibrate(c, raw[c]), 4)
        findings.append({"label": c, "prob": p, "above_threshold": bool(p >= THR[c])})
    return {"findings": findings, "model": NAME + (" + platt" if CAL else "")}


def gradcam(path, label, out_png):
    """Save a Grad-CAM overlay for `label` and return the file path."""
    img = _image(path)
    g = CAM(input_tensor=NORM(img)[None].to(DEV),
            targets=[ClassifierOutputTarget(MODEL_CLASSES.index(label))])[0]
    base = np.asarray(img, dtype=np.float32) / 255
    overlay = show_cam_on_image(np.stack([base] * 3, -1), g, use_rgb=True)
    out = pathlib.Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(out)
    return str(out)
