---
type: knowledge
verified: 2026-12-17
confidence: high
---

# datasets-inventory

Sizes via `ls -lh`; facts from `docs/dataset_provenance.md` (big h5s never opened):

- `structs_train_final.h5` (root, 8.3G) — legacy, 4,999 structs; superseded partial build.
- `structs_training_mk2.h5` (37G) — mk2, 865 features, 20,090 structs. A different 39G same-named copy in `foldtree2/notebooks/` has 857 features; not interchangeable.
- `structs_training_mk3.h5` (7.2G, 2024-09) — absent from provenance doc; unverified.
- `foldtree2/structalnfinal.h5` — symlink to `/mnt/data1/.../`, 85.8G; legacy, 45,853 struct_align reference graphs.
- `/mnt/data2/datasets/`: `ft2_train_final.h5` (35.4G, legacy, 20,089 AF-Monomer-v2), `ft2_train_half.h5` (17.6G, seeded 50% Optuna subset), `structs_structalign_mk2.h5` (95G, mk2, 45,853).
- `reps_alpsrun.h5`, `prody_mptest.h5` (1.8K each) — write-path smoke tests; empty `structs` group only.
- `families/` — `examples/` (encoded.fasta/.hex + RAxML outputs), `gpcr/` (empty), `Information_benchmark/` (OMA marker genes + CSVs).
- `alphafold_benchmark/` — 6 families (F1/FO ATP synthase, Hap2, rhodopsin, RuBisCO): FoldSeek outputs, `input_structs/`, results CSV; no README.
- `oma_markergene_files.csv` — 500 OMA-id → marker-gene FASTA mappings.
- `plddt_dataset.json` — 6.4K flat list of 1,128 ints; no code reference found (orphan?).
- `phylo_info_results/` — 3 encoder dirs (20/30/40-char) with `phylo_info_*.csv/png`.
- `benchmark_output/` — ~11k entries; see [[experiment-artifacts]]. Format: [[dataset-formats]].