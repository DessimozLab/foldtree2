---
type: knowledge
verified: 2026-12-17
confidence: high
---

# cli-makesubmat

`makesubmat` console script (`foldtree2/makesubmat.py`) generates structure-based substitution matrices: the model-specific alphabet sidecar files that `foldtree2` tree building consumes ([[cli-foldtree2-treebuilder]], [[pipeline-overview]]).

**Method** (staged flags `--download_structs`, `--convert_to_pyg`, `--align_structs`, `--encode_alns`):
1. Download representative AFDB structures (`--nstructs`, default 5, from a dataset like `structalignmk4.h5` via `--dataset`).
2. Convert PDB→PyG graphs, align with Foldseek to find homologous regions (`foldtree2/src/trees/foldseek2tree.py`).
3. Encode aligned structures with the trained model into the discrete alphabet.
4. Count symbol substitution frequencies from the structural alignment, applying filters (`--fident_thresh` 0.3) and options (`--weight_mode henikoff`, `--bg_mode`, `--pseudocount`, `--scaling_factor`), with optional convergence monitoring (`--monitor-convergence`, thresholds, plots, `--metrics-json`).

**Outputs** (named after `--modelname`, default dir `models/`):
- `MODEL_mafftmat.mtx` — MAFFT text matrix (log-odds by default, raw counts optional).
- `MODEL_submat.txt` — RAxML-NG `MULTI{n}_GTR{...}` matrix.
- `MODEL_pair_counts.pkl` — charmaps/pair-count pickle (also accepts a bare 5-tuple).

These defaults exactly match what `ft2treebuilder.py` infers from the encoder path. See [[dataset-formats]] for the training/alignment HDF5 inputs.
