---
type: reference
verified: 2026-12-17
confidence: high
---

# packaging-and-ci

Build, distribution (pip + conda), and CI for FoldTree2. Layout: [[repo-layout]].

## Pip

`pyproject.toml` (PEP 621, setuptools), version 0.1.0. Ten console scripts, notably `foldtree2`/`ft2treebuilder` (→ `foldtree2.ft2treebuilder:main`), `makesubmat`, and wrappers `hex2maffttext`, `maffttext2hex`, `mad`, `raxml-ng` (→ `foldtree2.mafft_wrappers`). Package-data ships config YAML/CSV and **bundled Linux ELF executables** (`mafft_tools/`, `madroot/mad`, `raxml-ng/raxml-ng`).

`setup.py` is build hooks only: `LinuxWheel` forces tag `linux_x86_64` and raises elsewhere — bundled binaries make wheels platform-specific, never universal. `RuntimeBuild` strips scratch modules; `MANIFEST.in` mirrors includes for sdist, prunes tests/notebooks/workflow.

## Conda

`conda-recipe/meta.yaml` reads version from `pyproject.toml`, skips non-linux64; `build.sh` pip-installs (same entry points as the wheel); `post-link.sh` warns **model bundles are not included**. `conda-pydssp/` repackages the pydssp 0.9.1 wheel as conda. `.conda_build_ignore` stages a minimal tree (no `*.h5`, notebooks, data; only `models/production/`).

## CI (`.github/workflows/`)

- **Python Distribution** (`python-publish.yml`): PRs, relevant dev pushes, releases; validates sdist+wheel; only releases publish to PyPI (Trusted Publishing).
- **Conda Validation** (`test-conda-build.yml`): PRs/pushes/manual; Linux-64 build + tests, no publish.
- **Conda Release Build** (`build-conda-package.yml`): release/manual; tag must equal `v<version>`; publishes to anaconda.org.
- **Docs** (`docs.yml`): main/dev; `scripts/check_documentation.py` + unittest subset, Sphinx `-W`, Pages deploy from main.