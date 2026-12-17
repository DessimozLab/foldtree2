---
type: knowledge
verified: 2026-12-17
confidence: high
---

# cli-foldtree2-treebuilder

`foldtree2` (and alias `ft2treebuilder`) console scripts, defined in `foldtree2/ft2treebuilder.py` via `pyproject.toml` `[project.scripts]`. Runs the full structure→tree pipeline ([[pipeline-overview]]).

**Required**
- `--structures`: glob of PDB files (a bare directory gets `*.pdb` appended).

**Model bundle** — either `--model <stem>` (expands to `<stem>_encoder.pt` + `<stem>_decoder.pt`) or `--encoder` + `--decoder`. Default sidecar files next to the encoder, all produced by `makesubmat` ([[cli-makesubmat]]):
- `*_mafftmat.mtx` (`--mafftmat`), `*_submat.txt` (`--submat`), `*_pair_counts.pkl` (`--charmaps`).

**Key options**
- `--outdir`, `--output_prefix` (default derived from encoder name), `--ncores` (8), `--raxml_iterations` (20), `--raxmlpath`, `--device`, `--aapropcsv`.
- `--bs` (bootstrap, `--bs-metric fbp`), `--redo`/`--overwrite`, `--root` (MAD rooting), `--verbosity` 0/1/2.
- Ancestral: `--ancestral` (RAxML-NG ASR + decoder sequence prediction), `--ancestral-indel` (ARPIP binary, `--arpip`, `--indel_lambda` 10.0, `--indel_mu` 0.01; not bundled).
- `--maffttext2hex` / `--maffthex2text`: executable paths (defaults assume PATH lookup; bundled copies via [[cli-mafft-wrappers]]).

Outputs in `--outdir`: `<prefix>_encoded.fasta`, hex/ASCII intermediates, `.raxml_aln.fasta`, `<prefix>.raxml.bestTree`, plus ancestral files. See [[dataset-formats]] and [[repo-layout]].
