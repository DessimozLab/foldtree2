---
type: knowledge
verified: 2026-12-17
confidence: high
---

# train-script-families

Four training families in `foldtree2/` (scripts at package top level; context in [[training-overview]]).

## End-to-end encoder/decoder training

- `learn_lightning.py` — `FoldTree2Model` LightningModule; the general VQ-VAE encoder trainer with the widest strategy menu (ddp/ddp_spawn/fsdp/deepspeed/ddp_sharded/dp).
- `learn_monodecoder.py` — joint `MultiMonoDecoder` training (`foldtree2/src/models/mono_decoders.py`); richest loss stack (recon, FAPE, LDDT, quaternion, D3 recovery, uncertainty weighting).
- `learn_sup_decoders.py` — trains decoders on a *frozen* encoder for downstream tasks (energy, geometry, contact prediction).


## Geometry refiners

- `learn_geometry_lightning.py` — `GeometryFocusedModule` + `GeometryOnlyDataModule`; geometry-only loop ported from notebook experiments.
- `learn_production_geometry_se3_lightning.py` and `learn_production_staged_transformer_geometry.py` — subclass `GeometryFocusedModule` to train SE(3)/staged-transformer refiners on frozen production encoder/decoder outputs.

## SE(3) cache-based experiments

- `train_se3_lightning.py` — cache-only deterministic DDP trainer for a residue SE(3) refiner (resume/warm-start with provenance checks).
- `train_se3_decoder_fusion.py`, `train_distance_restraints.py` — bounded experiments reusing frozen features.
- Support: `se3_cache.py` (verified frozen bundles), `se3_gradient_accumulation.py` (float64 grad sums), `se3_validation.py` (paired evaluation).
