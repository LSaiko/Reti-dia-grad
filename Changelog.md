# Changelog — Reti-dia-grad

Dates from git history (19 commits, 2026-09-10 to 2026-09-12).

## Unreleased (branch `ci/add-tests-and-ci`)
- Tests: `tests/test_synthetic.py` (10 pytest tests: data de-leaking, class weights, model freezing, Grad-CAM, predict errors, evaluate) and GitHub Actions `tests.yml`.

## Docs (branch `docs/claude-docs-and-model-cards`)
- Docs: add `CLAUDE.md`, `overview_architecture.md`, `MODEL_CARD.md`, this changelog.

## 2026-09-12
- Study wrapped up; Grad-CAM border finding investigated; `blocks[4]` target layer made default.
- `checkpoints_grade1fix/best.pt` set as default model.
- MIT license and landing page added.

## 2026-09-11
- Discriminative-LR fine-tune recorded (test QWK 0.723).
- `--boost-class/--boost-factor` added; grade-1 boost run recorded (QWK 0.710, grade-1 F1 0.112).
- README embeds confusion matrix and per-grade Grad-CAM gallery; `predict.py` error handling; dataloader worker OOM fix.

## 2026-09-10
- Initial scaffold, baseline training and infrastructure fixes (dataloader stall diagnosis).
