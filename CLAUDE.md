# CLAUDE.md — Reti-dia-grad

5-class diabetic retinopathy grading (EfficientNet-B3 via `timm`, 300x300) with from-scratch Grad-CAM. Study is **wrapped up** (best QWK 0.723; 0.80 target not reached). See `README.md`, `TASKS.md`, `MODEL_CARD.md`, `overview_architecture.md`.

## Claude role
**Reviewer / maintainer only.** No runtime Claude call. A future Synthesizer for ambiguous grades would receive only the prediction JSON and never change the grade; not implemented.
- NEVER: quote a metric not in README/TASKS/eval output. Unknown = `TODO`.
- NEVER: call this a medical device or compliant; README says research/portfolio only.
- NEVER: commit data (APTOS 2019, EyePACS: Kaggle terms) or checkpoints.
- Keep the default model `checkpoints_grade1fix/best.pt` unless the owner decides otherwise (a stated judgment call, see README Conclusion).

## Confidence
Softmax over 5 grades. Portfolio three-band routing (HIGH >= 0.80, AMBIGUOUS 0.55–0.79, LOW < 0.55) is **not** implemented; temperature scaling for calibration is listed as future work. For grades 0/1 the model is weakest, so an AMBIGUOUS band would matter most there.

## Commands
```
python train.py --no-freeze --lr 3e-4 --backbone-lr 3e-5 --boost-class 1 --boost-factor 4.0   # boosted run (see README for full recipe)
python evaluate.py ...          # QWK, accuracy, referable-DR sens/spec, confusion matrix
python predict.py <image>       # single image + Grad-CAM
pytest -q                  # tests/test_synthetic.py (synthetic, CPU); also python test_gradcam.py
```
(`TODO`: confirm exact CLI flags with `--help` before quoting.)

## Conventions
- Metrics on de-leaked, originals-only val/test (`data.py`).
- Grad-CAM target layer defaults to `blocks[4]` (19x19); `target_layer_coarse()` keeps `conv_head`.
- Windows: on-access scanners (e.g. VPN threat protection) can throttle dataloaders to ~1 file/s; see TASKS.md.
- GPU: RTX 5060 8 GB, torch cu128. Palette for new charts: `#22d3ee`, `#f97316`, `#94a3b8`.

## Regulatory language (IEC 62304 / ISO 14971)
README maps artifacts to 21 CFR 820.30 design-control elements informationally. Not a compliance claim; no risk-management file, human-factors work or external validation exists.
