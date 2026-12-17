---
type: reference
verified: 2026-12-17
confidence: high
---

# repo-layout

Top-level map of the FoldTree2 repo. Detail: [[packaging-and-ci]], [[testing]], [[agent-config]].

## Entries

- `foldtree2/` — package: models, datasets, CLIs, `config/`, bundled ELF tools, `tests/`.
- `scripts/` — dev/orchestration scripts, incl. `scripts/optuna_alphabet/` (HPO).
- `conda-recipe/`, `conda-pydssp/` — conda recipes; `.github/workflows/` — CI.
- `configs/`, `benchmark_configs/`, `benchmark_output/` — run/benchmark config + outputs.
- `docs/` — Sphinx docs + committed `*_evidence/` JSON/PNG evidence.
- `alps/` — ALPS/SE(3) side area; `workflow/` + `.snakemake/` — workflow machinery.
- `vault/`, `.vault-tools/` — Obsidian vault + gitignored tooling.
- `.agents/`, `.codex/` — empty placeholder dirs ([[agent-config]]); `.vscode/` — env settings.
- `AGENTS.md` — agent instructions; `pyproject.toml` + `setup.py` + `MANIFEST.in` — packaging.
- `foldtree2.yml` (runtime env: py3.9, CUDA 12), `environment-dev.yml` (dev: py3.10).
- `README.md`, `LICENSE.txt` (MIT), `.gitmodules` (submodule DessimozLab/protein_comparison_tool).
- Not in git: `alphafold_benchmark/`, `families/`, `figures/`, `runs/`, `models/` (conda staging allows only `models/production/`), `tmp/`, `output/`; plus `.venv*/`, `lightning_logs/`, `.mlflow/`, `mlruns/`, `.pytest_cache/`, `.playwright-cli/`, `foldtree2.egg-info/`.
- Stray gitignored root artifacts: `structs_*.h5`, `reps_alpsrun.h5`, `plddt_dataset.json`, `oma_markergene_files.csv`, `test_monodecoder_*.svg`.

## Not in git

`.gitignore` is broad: checkpoints/models, data (`*.h5`, `*.csv`, `*.json`, `*.pdb`, `*.fasta`, `*.txt`), logs/runs, images, pickles/weights. Exceptions: benchmark cohort configs, `foldtree2/config/3diphy_submats/` provenance, `docs/*_evidence/`. Never assume root data files are versioned.