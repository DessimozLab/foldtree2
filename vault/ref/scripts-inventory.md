---
type: reference
verified: 2026-12-17
confidence: high
---

# scripts-inventory

Top-level inventory of `scripts/` (analysis/ops scripts grouped by filename; not part of the installed package). See [[repo-layout]] and [[pipeline-overview]].

**Diagnostics & benchmarks**
- `aa_baseline_confound_audit.py`, `diagnostics_aa_phylogeny.py`, `diagnostics_tcs_gap.py`, `matrix_sharpening_test.py`, `check_distribution.py` — sequence-baseline confounds, TCS gaps, matrix sharpening.
- `benchmark_common.py`, `benchmarks/`, `se3/` — benchmarking harnesses (SE3 variant training).
- `run_embedding_comparison.sh`, `compare_training_logs.py`, `geometry_mlflow.py` — run/log comparison tooling.

**Data & taxonomy builders**
- `analyze_oma_groups.py`, `build_oma_group_map.py`, `audit_cath_chains.py`, `rebuild_cath_families.py`, `cath/`, `alphabets/`, `optuna_alphabet/` — OMA/CATH groups, alphabet variants.
- `build_mk2_half_subset.py`, `d3_scratch_convert.py`, `stage_conda_source.py`, `relocate_workstation_data.sh` — dataset prep/packaging.

**Training queues & ops**
- `queue_contact_*.sh`, `run_monodecoder_configs.sh` — SLURM/HPC submission queues.
- `clear_gpu_memory.sh`, `kill_zombie_processes.sh`, `curnagl/` — cluster housekeeping (UNIL curnagl).

**Case studies & misc**
- `case_study_b_decomp.py`, `contact/`, `ancestral/`, `check_documentation.py`, `phylogenetic_information_gain.spec.example.json`.
- Packaging/CI: `smoke_test_conda_cli.sh`, `test_conda_packaging.sh`, `README.md`. See also [[model-bundles]], [[configs-inventory]].
