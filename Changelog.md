# Changelog — Reti-dia-grad

Dates from git history (19 commits, 2026-09-10 to 2026-09-12).

## Unreleased
- Docs: add CI status, Python version and license badges to the top of `README.md`.

## 2026-12-06 (branch `chore/tick-stale-tasks-2026-12`)
- TASKS.md: ticked 2 stale boxes, each evidenced by commit:

| TASKS.md item | Evidence |
|---|---|
| Overlay images embedded in README | `0699019` (confusion matrices + Grad-CAM gallery in `docs/img/`); `17538f3` (`_fine` set). README currently shows 4 of 5 grades (grade 1 row missing; TODO owner) |
| Border-finding follow-up with shallower target layer | `17538f3` (`model.py` `target_layer()` → `blocks[4]`; residual padding-edge artifact documented in README) |

- Left unticked (no evidence or owner decision): 300 px / ImageNet normalization check (ImageNet mean/std match; local timm 1.0.27 pretrained config lists 288/320 input, not 300); pipeline diagram (text-only block in `overview_architecture.md`); stretch items (external validation, TTA, ONNX, ordinal head); all `[?]` decision items.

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
