# Model Card — Reti-dia-grad

> Research/portfolio. **Not a medical device**; not cleared or approved. Regulatory vocabulary is informational.

## Details
- EfficientNet-B3 (`timm`, ImageNet-pretrained), 300x300 input, 5-class softmax, AMP, AdamW, cosine LR, class-weighted cross-entropy.
- Three configurations: frozen-backbone baseline (`checkpoints/`), full fine-tune with discriminative LR 3e-4 / backbone 3e-5, 15 epochs (`checkpoints_ft/`), and the same with grade-1 weight boosted 4x (`checkpoints_grade1fix/`, **default**).
- Weights are local only.

## Data
APTOS 2019 (3,662 images) + EyePACS (~88k), merged, offline-augmented train set; val/test de-leaked at source level and restricted to originals. Test split: 8,741 images. Label skew: grade 0 about 74%, grades 3–4 about 3% on un-augmented images. Licences are the Kaggle competition terms.

## Results (held-out test, from README)
| Metric | Baseline | Fine-tune | + grade-1 boost (default) |
|---|---|---|---|
| QWK | 0.702 | 0.723 | 0.710 |
| Accuracy | 0.820 | 0.840 | 0.821 |
| Referable-DR sensitivity | 0.68 | 0.698 | 0.674 |
| Referable-DR specificity | 0.95 | 0.954 | 0.960 |
| Grade-1 recall | 0.08 | 0.03 | 0.111 |
| Grade-1 F1 | 0.09 | 0.04 | 0.112 |

Per-class F1 (default): 0: 0.91, 1: 0.11, 2: 0.63, 3: 0.19, 4: 0.68. The 0.80 QWK target was not reached.

## Intended use
Teaching/portfolio study of imbalanced ordinal grading with explainability.

## Out of scope
Screening, diagnosis or triage; cameras/populations not in APTOS/EyePACS.

## Limitations (from README)
No external validation; no subgroup analysis; merged datasets with unmeasured domain shift; likely label noise at the grade 0/1 boundary; single run per config, no seed variance; Grad-CAM reviewed on 10 images only, residual border artifact; confidences uncalibrated.

## Risks and controls (ISO 14971-style)
| Hazard | Control | Status |
|---|---|---|
| Mild DR missed | Boosted-weight default | Open (recall 0.111) |
| Referable DR missed | Reported sensitivity 0.674 | Open |
| Over-trust in heatmaps | Limitations stated | Open |

## Verification evidence (IEC 62304 language)
Held-out metrics, confusion matrices (`docs/img/`), Grad-CAM samples (`results/`), `test_gradcam.py`, `tests/` and CI (code paths only, not accuracy). No requirements specification or risk file (`TODO`).

## Next steps (README ranking)
Checkpoint ensemble, temperature scaling, focal loss, retinal-pretrained backbone, external validation.
