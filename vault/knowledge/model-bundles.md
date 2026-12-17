---
type: knowledge
verified: 2026-12-17
confidence: high
---

# model-bundles

`models/` holds ~18 top-level bundle directories (training/tuning runs: `notebook_*`, `tuning*`, `alpha`, `matrices`, `msa_reconstruction`, plus `production/`).

## Production bundles

`models/production/` contains five alphabet-size bundles: `10char_minimal_decoder` … `50char_minimal_decoder`. Each bundle pairs:

- **Encoder checkpoint** (`*_encoder*.pt`) and **decoder checkpoint** (`*_decoder*.pt`), plus `*_encoder_state.pth` alternates.
- **`*_mafftmat.mtx`** — alignment matrix consumed by MAFFT.
- **`*_submat.txt`** — substitution matrix for RAxML-NG.
- **`*_pair_counts.pkl`** — character maps; `foldtree2/ft2treebuilder.py` defaults `--charmaps` to the encoder path with `.pt` swapped for `_pair_counts.pkl`.
- Extras: `*_aln_encoded.fasta`, `*_metrics.json`, `*_pair_counts_history.pkl`, convergence/evolution/final-matrices PNGs; some bundles keep `previous_matrices/`.

## Manifests and tuning runs

- `configs/production_models.yaml` maps size → directory → encoder/decoder/mafft/submat filenames (used by the tree-building pipeline and `se3_validation` configs).
- Optuna search results live in `models/tuning/<study>/` (`study.db`, `trial_00XX/`, `*_best.json`).

Trained bundles feed [[pipeline-overview]]; training scripts in [[train-script-families]].
