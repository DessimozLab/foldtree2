---
type: knowledge
verified: 2026-12-17
confidence: high
---

# bundled-executables

FoldTree2 ships prebuilt Linux x86_64 ELF binaries inside the package so tree building needs no external installs. All four are dynamically- or statically-linked GNU/Linux x86-64 executables — **no macOS/ARM builds**; on other platforms the Python wrappers fail or users must supply their own binaries (see [[cli-mafft-wrappers]] for the wrapper commands and [[dataset-formats]]/[[cli-foldtree2-treebuilder]] for when they run).

- `foldtree2/raxml-ng/raxml-ng` — RAxML-NG v1.2.2, **statically linked** (INSTALL.txt: "compatible with most recent Unix/Linux systems"; tested on Ubuntu, CentOS, Debian). The dir also keeps the original `raxml-ng_v1.2.2_linux_x86_64.zip`, LICENSE, and `data/` (test.fa, test.tre).
- `foldtree2/mafft_tools/hex2maffttext`, `foldtree2/mafft_tools/maffttext2hex` — MAFFT text↔hex alphabet converters (dynamically linked).
- `foldtree2/madroot/mad` — MAD minimal-ancestor-deviation tree rooter.

**Not bundled**: MAFFT itself (must be on PATH) and the ARPIP/bpp-ARPIP binary used for `--ancestral-indel` — `ft2treebuilder.py` checks `shutil.which(args.arpip)` and exits with a build instruction if missing.

Wrappers chmod 0o755 the binary at runtime in case the package extraction loses the executable bit.
