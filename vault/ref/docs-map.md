---
type: reference
verified: 2026-12-17
confidence: high
---

# docs-map

Map of `docs/` (551 files: 51 .md, 82 .rst, rest JSON/log/PNG evidence).

Core guides (read): `index.rst` (Sphinx landing + quick start); `overview.rst`; `api.rst`/`modules.rst` (API maps); `installation.md` (Linux x86_64/glibc≥2.34 only; pip/conda, CPU-first, LD_LIBRARY_PATH CXXABI fix); `user_guide.md` (structure phylogenetics via `ft2treebuilder`; no public model downloads yet); `training.md` (alphabet training + matrices); `experiments.md` (621-line benchmark-script guide); `final_benchmarks.md`; `releasing.md` (release gates); `geometry_mlflow.md` (MLflow UI :5000); `dataset_provenance.md` (h5 converter fingerprints — key for [[dataset-formats]]); `representation_conversion_guide.md` (PDB ⇄ RT ⇄ quaternion); `production_alphabet_readiness.md` (FT2-50); `documentation_maintenance.md`; `contact_dot_experiments.md`; `manuscript_methods_framework.md`.

`docs/cli/` (read): `README.md` index; `treebuilding.md`, `encoding.md` (pdbs-to-graphs, foldcomp2fasta), `matrices.md` (makesubmat), `training.md` (tune-monodecoder-bayes), `native_tools.md` (hex converters, raxml-ng, mad).

Auto-generated Sphinx stubs: ~110 `foldtree2.*.rst` module pages; `Makefile`/`conf.py`/`requirements.txt`.

Evidence trees (exist, not fully read): `se3_*` dirs (~300 JSON/logs/PNGs + matching `se3_*.md` reports), `curnagl_*` Slurm-affinity evidence, `results/`, `code_review_todo_2026-12-15.md`. Layout: [[repo-layout]]; artifacts: [[experiment-artifacts]].