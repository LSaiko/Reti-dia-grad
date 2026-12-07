# Architecture overview — Reti-dia-grad

## Purpose
Grade diabetic retinopathy severity (0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative) from fundus photographs and explain predictions with Grad-CAM. Research/portfolio; not a medical device.

## Data flow
```
APTOS 2019 + EyePACS (~90k source images) as ImageFolder train/val/test
  -> data.py: de-leak val/test vs train by source id; val/test = original un-augmented only
  -> on-the-fly Albumentations (train): Resize, CLAHE, RandomRotate90, HorizontalFlip, CoarseDropout, Normalize
  -> model.py: EfficientNet-B3 (timm) 5-class softmax
  -> train.py: AMP, AdamW, cosine LR, class-weighted CE (optional --boost-class), last.pt each epoch, best.pt on val QWK, --resume auto
  -> evaluate.py: QWK, accuracy, per-class, referable-DR (grade >= 2) sensitivity/specificity, confusion matrix
  -> predict.py / gradcam.py: prediction + Grad-CAM overlay (target blocks[4])
```

## Components
| Path | Role |
|---|---|
| `data.py` | loaders, de-leaking, worker caps |
| `model.py` | EfficientNet-B3 builder, `target_layer()` (blocks[4]), `target_layer_coarse()` (conv_head) |
| `train.py` | training loop, discriminative LR (`--backbone-lr`), class boost |
| `evaluate.py` | test metrics and plots |
| `gradcam.py` | Grad-CAM from scratch, `overlay_gradcam`, `batch_overlay` |
| `predict.py` | single-image inference with clean error handling |
| `docs/` | landing page and figures |
| checkpoints | `checkpoints/` (baseline), `checkpoints_ft/` (fine-tune), `checkpoints_grade1fix/` (default); local only |

## Design decisions
- Softmax rather than ordinal regression; QWK and class weights carry ordinal signal.
- Default model is the grade-1-boosted fine-tune: a screening tool blind to Mild DR is judged worse than a ~0.013 QWK loss.

## Risks (ISO 14971-style, informal)
| Hazard | Cause | Control | Residual |
|---|---|---|---|
| Missed mild DR | Grade-1 recall only 0.111 | Boosted default model | High, unresolved |
| Domain shift | Two datasets, different cameras | None | Unmeasured; no external validation |
| Misleading heatmaps | Low 19x19 resolution, padding edge artifact | Informal 10-image review | Open |
| Subgroup disparity | No subgroup analysis | None | Open |

## Verification (IEC 62304 language)
`tests/test_synthetic.py` (10 CPU tests, synthetic data), `test_gradcam.py`, CI in `.github/workflows/tests.yml`; held-out evaluation outputs.
