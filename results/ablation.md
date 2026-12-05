# Ablation on the test split

Test studies: 738 · seed 42 · fusion weight beta = not tuned

Text-only and fused columns are not available yet: data/text_cache.json is missing.
Run `python -m scripts.build_text_cache`, `python -m eval.calibrate`, then this command again.

| Class | AUC image only (95% CI) |
|---|---|
| Cardiomegaly | 0.929 (0.904–0.952) |
| Effusion | 0.929 (0.890–0.962) |
| Atelectasis | 0.798 (0.731–0.854) |
| Lung Opacity | 0.774 (0.716–0.826) |

System (fusion + critic on every test study): abstention 0.1% (1/738); per-label accuracy on answered studies 0.890.
