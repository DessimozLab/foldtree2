# Graph dataset provenance (HDF5)

Recorded 2026-12-16 for code-review item P1-4 (findings #13/#14/#15): the
training h5 files on disk were built by two different converter generations at
different times, and current-code reading does not fully describe the legacy
files. This doc records which converter built each dataset, from which source
PDBs, and which fingerprints identify each generation. Everything below was
verified against the files themselves (h5py metadata + edge-array reads) and
the source directories on 2026-12-16.

## Converter fingerprints

How to tell which generation built any given h5 (all verified on the files in
the inventory below):

| Property | legacy `pdbgraph.py` PDB2PyG | `pdbgraphmk2.py` PDB2PyG |
| --- | --- | --- |
| `node/res/x` width | 857 | 865 (857 + 8 track features) |
| edge `edge_attr` | 1-D float32 scalars | (n, 12) bond-type channels |
| window edges | \|i-j\| in {0, 1} only (includes self-pairs) | symmetric +-2 band |
| `windowrev` pairs | == backbone pairs transposed (bug, `pdbgraph.py:599`) | == window pairs transposed (benign duplicate) |
| `backbonerev` edge_index | identical to `backbone` (csr clobber bug, `:630-631`) | true reversed pairs |
| top-level layout | empty accession groups beside `structs` (`store_pyg` artifact) | `structs` only |
| extra node types | — | `cbcoords`, `chi`, `sc_centroid`, `q_true` |

Not a discriminator: the backbone `edge_index`-vs-`edge_attr` row mismatch
(e.g. 137 vs 68; self-loops added after attrs) exists in **both** generations
(#13) and is harmless only because the encoder consumes `contactPoints`
exclusively.

The legacy bugs above were patched in `pdbgraph.py` on 2026-12-15 (P1-5); any
file built before that date with the legacy converter carries them.

## Dataset inventory

1. `/mnt/data2/datasets/ft2_train_final.h5` — 35.4 GB, mtime 2026-07-27 21:03.
   **Legacy** `pdbgraph.PDB2PyG.store_pyg`. 20,089 structures.
   - Source: `/mnt/data2/datasets/structs/*.pdb` (20,090 files). The h5 key
     space is exactly the directory minus `I0EY06` (the only dir-only key;
     consistent with a per-file conversion failure — legacy `store_pyg` skips
     and continues). The mk2 builds below include `I0EY06` (20,090).
   - Build parameters fingerprinted from the data: contact cutoff **15 A**
     (max contactPoints edge distance 14.96-15.00 A over 5 sampled structs),
     `add_prody=False` (no `prody_*` edge types stored), 857 residue features,
     1-D edge_attr, 20,089 empty top-level groups.
   - Structures are AlphaFold Monomer v2.0 predictions — full TITLE scan
     2026-12-16: 20,090/20,090 source PDBs, zero experimental/crystal —
     so `plddt` = CA B-factor/100 is pLDDT-like (settles P1-8's AF2 check).
   - 476 `addH_` keys (7 `addH_addH_` double prefixes) are prody
     hydrogen-added variants stored as separate structures: 469 distinct
     accession bases, every one present as a plain file, i.e. 476
     sequence-identical duplicate files. Strip `^(addH_)+` for
     accession-keyed operations (#21).
   - Consumers: production 40-char training (857-feature encoders;
     `learn_monodecoder.py`, `test_monodecoders.ipynb`,
     `configs/production_alphabet.yaml`), and the half-set subset below.
   - **Builder invocation not preserved**: no script or notebook cell writes
     the filename `ft2_train_final.h5`. Surviving trace of the build session:
     `monomer_graph_trainingdata.ipynb` legacy cells (`store_pyg`,
     `distance=15`, `add_prody=False`, output name `structs_train_final_big.h5`)
     plus a corrupt 1.1 GB `structs_train_final_big.h5` in the data1 notebooks
     dir from the same day (15:18, bad object header — incomplete). The h5 key
     space proves the actual run globbed `datasets/structs` only: the
     notebook's current two-directory glob would also have pulled in the
     25,849 `foldtree2/structs` accessions, which are absent. Treating the
     notebook cell as the builder lineage is an inference, not a preserved
     command.

2. `/mnt/data2/datasets/ft2_train_half.h5` — 17.6 GB, mtime 2026-12-15 00:39.
   **Derived, not converted**: `scripts/optuna_alphabet/build_train_subset.py`
   (seed 20261215) keeps a seeded 50% of `ft2_train_final.h5` (10,044 of
   20,089), writing only the `structs` group with datasets copied verbatim —
   hence identical legacy schema fingerprints but no empty top-level groups.
   Consumer: legacy baseline runs; as of 2026-12-18 the Optuna screening
   trials moved to the mk2 half-set (entry 2b) per the A/B verdict in
   `vault/insights/mk2-converter-ab.md`.

2b. `/home/dmoi/projects/foldtree2/runs/mk2_ab/ft2_train_half_mk2.h5` —
   19.5 GB, built 2026-12-17 12:04. **mk2 converter, derived**:
   `scripts/build_mk2_half_subset.py` copies the mk2-schema
   (`structs_training_mk2.h5`, 865 residue features, (n, 12) edge_attr,
   `cbcoords`/`chi`/`q_true` node extras) rows for the exact 10,044
   half-set accessions in half-set key order, so `held_out_split(val_seed=7,
   0.1)` recomputes to the identical split as the legacy half-set (verified:
   10,044 structs, key order equal, res/x width 865, contactPoints edge_attr
   (468, 12)). Consumer: Optuna screening trials (optuna controller
   `build_spec` + pre-run spec builder, migrated 2026-12-18); A/B evidence
   in `runs/gpuq_mk2ab/training_metrics.json`.

3. `/mnt/data2/datasets/structs_structalign_mk2.h5` — 95.0 GB, mtime
   2026-03-18 17:39. **mk2** converter (matches the monomer notebook's
   structalign config: input `struct_align`, `ncpu=8`). 45,853 structures,
   865 residue features, (n, 12) edge_attr, `cbcoords` present, `structs`
   only at top level. Source: `/mnt/data2/datasets/struct_align/*/structs/*.pdb`
   (same key space as item 4). Reference graphs for matrix building.

4. `/mnt/data1/foldtree2-workstation-data/foldtree2/structalnfinal.h5` —
   85.8 GB, mtime 2026-02-07 (rsynced from the repo `foldtree2/` dir on
   2026-10-03, `runs/relocate_datasets_20261003.log`). **Legacy** converter:
   857 features, 1-D edge_attr, and 45,853 empty top-level groups (full scan
   2026-12-16: all 45,853 empty, 0 non-empty). Same
   struct_align source set as item 3 (45,853 structures, identical key space,
   no `addH_` keys). The legacy-era counterpart of item 3.

5. `structs_training_mk2.h5` — **two files share this name; do not assume they
   are interchangeable**:
   - Repo root `foldtree2/structs_training_mk2.h5` — 39.2 GB, mtime 2026-03-18.
     **mk2**, 865 features, 20,090 structures (includes `I0EY06`), source
     `/mnt/data2/datasets/structs` (matches the monomer notebook's structs
     config: `ncpu=20`).
   - `/mnt/data1/foldtree2-workstation-data/foldtree2/notebooks/structs_training_mk2.h5`
     — 39.0 GB, mtime 2026-05-22. mk2-style layout (`structs` only, no empty
     groups) but **857** residue features — most likely an early mk2 build
     predating the 8 track features, or a build from an older workstation
     checkout. Verify feature width against the target checkpoint before use.
   - The repo path `foldtree2/notebooks/structs_training_mk2.h5` is a symlink
     to the data1 copy since the 2026-10-03 relocation.

6. `foldtree2/structs_train_final.h5` (repo root) — 8.9 GB, mtime 2025-12-17.
   **Legacy**, 4,999 structures, 857 features, empty top-level groups. Early
   partial build, superseded by item 1.

7. `/mnt/data1/foldtree2-workstation-data/foldtree2/notebooks/structs_train_final_big.h5`
   — 1.1 GB, mtime 2026-07-27 15:18. **Corrupt** (bad object header);
   incomplete artifact of the item-1 build session (same-day name lineage).
   Unusable; delete or ignore.

## Rebuild guidance

- Bond-type edge features (#14) require an mk2 rebuild: the `pdbs-to-graphs`
  CLI (`foldtree2/scripts/pdbs_to_graphs.py`) or the monomer notebook's mk2
  cells produce 865-feature, (n, 12)-channel graphs from the same source PDBs.
- An mk2 rebuild is **not** a drop-in for the retained production encoders:
  those expect 857 features (`docs/training.md`). Rebuild means retraining,
  and never regenerate a running job's dataset in place (`docs/cli/encoding.md`).
- A file's converter generation is settled by the fingerprint table above;
  metadata-only h5py reads are enough (no full-array scans needed).