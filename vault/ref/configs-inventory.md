---
type: reference
verified: 2026-12-17
confidence: high
---

# configs-inventory

Two config locations; no Hydra — plain `argparse --config` + `yaml.safe_load`.

## `configs/` (repo root, ~34 entries)

- **Trainer hyperparameter YAMLs**: `example_config.yaml` / `config_notebook_*.yaml` / `config_test_monodecoders_notebook.yaml` (for `learn_monodecoder.py`), `config_with_warmup.yaml`, `config_cosine_restarts.yaml`, `config_linear_warmup.yaml`, `config_commitment_scheduling.yaml` (VQ commitment-cost warmup), `config_large_batch.yaml`, `config_large_model_fsdp.yaml`, `config_deepspeed_stage3.yaml`, `config_multi_gpu_training.yaml`, `config_muon_training.yaml`, `config_folding_refiner.yaml`, `config_all_three_decoders.yaml`.
- **SE(3) experiment configs**: `se3_validation_{smoke,pilot,overfit}.yaml`, `se3_revised_pilot.yaml`, `se3_larger_local.yaml`, `production_geometry_se3_smoke.yaml`, `se3_distance_head_input.yaml` (cache paths, seed, global batch, devices/nodes, output dir).
- **Production manifest**: `production_models.yaml` (JSON-style; see [[model-bundles]]).
- **Subfolders**: `learn_geometry/` (2 geometry-refiner YAMLs), `clariden_se3/` (~33 HPC trial YAMLs: small/medium/large, fp64 debug, node-count variants + budget JSONs).
- Misc: `requirements-mlflow.txt`, `oma_benchmark_cohort.json`, `oma_fixed_species_tree.nwk`.

## `foldtree2/config/` (package data, 5 entries)

Not hyperparameters: tool paths (`config.yaml` → raxml/mad/mafft binaries), sample `1eei.pdb` (+`addH_1eei.pdb`), `aaindex1.csv`, `3diphy_submats/`.
