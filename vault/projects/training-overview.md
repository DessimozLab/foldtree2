---
type: project
verified: 2026-12-17
confidence: high
---

# training-overview

FoldTree2 trains graph neural networks (PyTorch + PyTorch Lightning, torch_geometric) that encode protein 3D structures into discrete tokens for phylogenetics.

## Inputs

- Preprocessed structure sets in HDF5 (e.g. `structs_training_mk2.h5`, `structs_train_final.h5` at repo root), parsed per-structure by `foldtree2/src/graphs/pdbgraph.py` and served via torch_geometric DataLoaders — see [[dataset-formats]].
- Optional external signal: AA-prop tables resolved through `foldtree2/src/graphs/config_paths.py` (`resolve_aapropcsv_path`).

## Framework and workflow

1. Pick a training script family — see [[train-script-families]].
2. Pass a YAML hyperparameter file via `--config` (argparse + `yaml.safe_load`, no hydra) plus CLI overrides; inventory in [[configs-inventory]].
3. Train with `pl.Trainer`; multi-GPU via DDP/FSDP/DeepSpeed strategies.
4. Outputs land as checkpoint bundles under `models/` (layout in [[model-bundles]]); run artifacts go to `lightning_logs/`, `runs/`, MLflow — see [[training-infra]].

## Typical use

Trained encoder + decoder bundles feed the downstream pipeline (tokenize → MAFFT → RAxML-NG tree building), described in [[pipeline-overview]] and [[repo-layout]].
