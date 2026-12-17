---
type: reference
verified: 2026-12-17
confidence: high
---

# testing

Test layout and conventions for FoldTree2. See [[repo-layout]], [[packaging-and-ci]].

## Where tests live

`foldtree2/tests/` is the real suite: ~60 `test_*.py` files covering training protocols, SE(3)/geometry (`test_se3_*` — largest cluster), contact levers/objectives, CATH generation, distance learning, optuna search, ancestral reconstruction, and packaging contracts (`test_conda_staging.py`, `test_distribution.py`, `test_documentation.py`). `testing_*.py` files are scratch/manual drivers, not automated tests.

Caution: `foldtree2/test/` (singular) is **not** a test dir — it holds alignment/tree artifacts from an `ft2treebuilder` run. The whole `foldtree2.tests` package is excluded from installs.

## How to run

Mixed conventions: `unittest.TestCase` classes (majority, e.g. `python -m unittest foldtree2.tests.test_training_protocol`) and pytest-style files using `@pytest.mark.parametrize` (e.g. `test_se3_conditioning.py`). CI runs only the packaging-contract subset via `python -m unittest` (`.github/workflows/docs.yml`).

No `pytest.ini`, `conftest.py`, or marker registration exists — plain discovery only. `.pytest_cache/v/cache/lastfailed` holds a backlog of known-failing tests (contact-lever epoch-resume, contact-objective checkpoints), so a red cache is expected, not necessarily new breakage.