---
type: reference
verified: 2026-12-17
confidence: high
---

# experiment-artifacts

Where FoldTree2 experiment outputs live and how they are named.

- `runs/` — 348 entries (311 dirs, 37 files). Naming: `<experiment>` optionally suffixed `_YYYYMMDD_HHMMSS` (291 carry timestamps). Contains Lightning runs (`protein_lightning/version_N/hparams.yaml`), alphabet sweeps (`10_embeddings_all_decoders*`…`40_*`, matching `benchmark_configs/`), screening (`ab500_*`, `gpuq_*`, `trial_*`), contact-objective experiments (`contact_objective_*_2026102{6,7}`), SE3 runs with bundled `sources/` snapshots, loose logs, backups.
- `lightning_logs/` — 112 `version_N/` dirs (Lightning CSV metric logs).
- `mlruns/` — empty MLflow tracking dir (see `docs/geometry_mlflow.md`).
- `benchmark_output/` — ~11k entries: per-family/per-sequence artifacts (`<id>_aa.fasta`, `*_db*` RAxML dirs, `*_results.csv`) + summaries (`benchmark_results.json`, `alphabet_benchmark_dataset.csv`, `family_results_full.pkl`, `information_content_benchmark_dataset.h5`). Configs `benchmark_configs/`: 14 YAMLs `config_{10..40}0_embeddings[_norm].yaml` (alphabet-size × normalization sweep).
- `output/` — only `jupyter-notebook/` (scratch).
- `figures/` — per-epoch reconstruction PNGs (`final_<alphabet>_reconstruction_epoch_N.png`), `epoch_N/` subdirs, `cover/`, SVGs; stray `test_monodecoder_last_figure*.svg` at repo root.

Datasets: [[datasets-inventory]]; format: [[dataset-formats]]; layout: [[repo-layout]].