# NIH ResNet-18 (Ahmed) — the "second opinion" model

Trained by Ahmed Amokrane on NIH ChestX-ray14 (Kaggle): ImageNet-pretrained ResNet-18, 5-class multi-label head
(Infiltration, Effusion, Atelectasis, Nodule, Mass), patient-level splits, NIH official `test_list.txt` as test set.

| | |
|---|---|
| Images | train 40,222 · val 9,783 · test 25,596 |
| Best epoch | 10 (val mean AUC 0.8006) |
| Test mean AUC | 0.754 (per class in `resnet18_5cls_final_table.csv`, patient-level 95% CI) |
| Weights | `ml/artifacts/resnet18_5cls_best.pth` |
| Thresholds | `resnet18_5cls_thresholds.json` (NIH validation, F1-optimal) → `ml/artifacts/nih_resnet18_thresholds.json` |

Used by `ml/vision_nih.py` in the app's *Second opinion (NIH model)* tab only. It does not feed fusion, the critic or
the report: its classes are not the contract's (`ml/labels.py`).

Files: metrics (`*_final_table.csv`, `*_test_metrics.csv`, `*_summary.json`), training curve (`*_history.csv`),
test predictions, ROC and Grad-CAM figures, and the image lists of the three splits (`*_5cls.csv`).
