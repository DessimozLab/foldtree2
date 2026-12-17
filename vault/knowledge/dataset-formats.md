---
type: knowledge
verified: 2026-12-17
confidence: high
---

# dataset-formats

All structure HDF5 files share one layout: `structs/<accession>/node/<NodeType>/x` plus `edge/<src>_<rel>_<dst>/{edge_index,edge_attr}`. Written by `PDB2PyG.store_pyg` in `foldtree2/src/graphs/pdbgraphmk2.py` (legacy variant `pdbgraph.py`); CLIs: `foldtree2/scripts/pdbs_to_graphs.py` (`pdbs-to-graphs`) and `foldtree2/encode_pdbs.py` (resumable, checkpoint manifest beside the h5).

Residue graph (mk2): node types `AA`, `coords`/`cbcoords`, frames `R_true`/`t_true`/`q_true`, `bondangles`, `plddt`, `positions`, `ss`, `chi`, `sc_centroid`, track features (`contact_number`, `wcn`, …), `res`, Fourier, singleton `godnode`. Edges: `backbone`, `backbonerev`, `contactPoints`, `window`, `windowrev`, `hbond`, optional `prody_*`. mk2 `edge_attr` is (n, 12): distance + 5 relation one-hots + 6 bond-type one-hots.

Two generations (fingerprints in `docs/dataset_provenance.md`): legacy = 857 residue features, 1-D edge_attr; mk2 = 865 (+8 track), (n,12) attrs, root-attr schema. Production encoders expect 857 — not interchangeable.

Tokens: encoder emits one character per residue (byte ordinals 1..N; vocab e.g. 51 = 50 states + gap). Encoded FASTA → hex via `hex(ord(c))` (`foldtree2/src/models/encoder.py`, `foldtree2/makesubmat.py`); MAFFT-unsafe chars → 0xf7–0xff. `foldtree2/mafft_tools/hex2maffttext`/`maffttext2hex` (compiled C) convert hex to MAFFT text. Example: `families/examples/encoded.hex`. Sizes: [[datasets-inventory]]; pipeline: [[pipeline-overview]].