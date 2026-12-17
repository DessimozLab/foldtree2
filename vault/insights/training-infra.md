---
type: insight
verified: 2026-12-17
confidence: high
---

# training-infra

## Where run artifacts live

- `lightning_logs/` — Lightning default log root; ~112 `version_*` dirs from past runs.
- `mlruns/` — MLflow tracking root, currently empty; MLflow support exists (`scripts/geometry_mlflow.py`, `configs/requirements-mlflow.txt`).
- `runs/` — ~348 experiment dirs (e.g. `runs/se3_validation/{cache,smoke}`, `runs/optuna_alphabet/`); SE(3) configs point `cache:`/`output:` here.
- `output/` — notebook-figure output (`jupyter-notebook/`).
- `models/tuning/<study>/study.db` — Optuna study databases; search drivers in `scripts/optuna_alphabet/` (`optuna_controller.py`, `trial_pipeline.py`, `remote_runner.py`).

## GPU/DDP conventions

- Default multi-GPU strategy: `ddp_find_unused_parameters_true`; SE(3) trainer uses `DDPStrategy(find_unused_parameters=True, broadcast_buffers=False)`, `precision='32-true'`.
- Determinism: `train_se3_lightning.py` enforces `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `use_deterministic_algorithms(True)`, TF32 off, seed 42; `learn_*.py` set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **AGENTS.md (repo root)**: the `foldtree2` conda env is CUDA-capable but sandboxed shells may hide NVIDIA devices — verify with `torch.cuda.is_available()` outside the restricted sandbox; use `--accelerator cuda --devices 2 --strategy ddp_find_unused_parameters_true` for multi-GPU Lightning runs.

Context: [[training-overview]], [[train-script-families]], [[repo-layout]].
