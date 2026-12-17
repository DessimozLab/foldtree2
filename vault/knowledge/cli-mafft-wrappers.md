---
type: knowledge
verified: 2026-12-17
confidence: high
---

# cli-mafft-wrappers

`foldtree2/mafft_wrappers.py` provides Python console-script wrappers that locate bundled binaries inside the installed package (and chmod +x them if needed), defined in `pyproject.toml`:

- `hex2maffttext` (`foldtree2/mafft_tools/hex2maffttext`): converts a hex-token alignment (space-separated 2-byte codes like `41 42`, `--` for gaps) back into MAFFT's single-character text alphabet.
- `maffttext2hex` (`foldtree2/mafft_tools/maffttext2hex`): the reverse — MAFFT text alignment output → hex tokens.
- `mad` (`foldtree2/madroot/mad`): roots an unrooted Newick tree by minimal ancestor deviation (MAD); used by `--root` in [[cli-foldtree2-treebuilder]].
- `raxml-ng` (`foldtree2/raxml-ng/raxml-ng`): passthrough to the bundled RAxML-NG v1.2.2.

**Hex token format**: the encoder's discrete alphabet (size = `num_embeddings`, up to 248 symbols) is mapped to bytes; characters clashing with FASTA/NEXUS/MAFFT specials (`> = < - space CR LF " #`, codepoints 0x20–0x3E) are swapped to 0xF6–0xFF before hex encoding. MAFFT `--text` mode can then handle alphabets far larger than the 20-letter amino-acid set. This is the bridge in stage 3–5 of [[pipeline-overview]].

Binaries and platform limits: [[bundled-executables]].
