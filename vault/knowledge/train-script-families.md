---
type: knowledge
verified: 2026-12-18
confidence: high
---

# train-script-families

Four training families in `foldtree2/` (scripts at package top level; context in [[training-overview]]).

## End-to-end encoder/decoder training

- `learn_lightning.py` — `FoldTree2Model` LightningModule; the general VQ-VAE encoder trainer with the widest strategy menu (ddp/ddp_spawn/fsdp/deepspeed/ddp_sharded/dp).
- `learn_monodecoder.py` — joint `MultiMonoDecoder` training (`foldtree2/src/models/mono_decoders.py`); richest loss stack (recon, FAPE, LDDT, quaternion, D3 recovery, uncertainty weighting). **Foldx: keep disabled by default** — `--output-foldx` is opt-in (`store_true`), no dataset in the inventory (mk2 or legacy) carries a `foldx` node type, and the `'foldx'` key in `geometry_cnn`'s `in_channels` is a dead config entry `CNN_geo_Decoder` never consumes; only the `foldx` decoder task (built solely under `--output-foldx`) would need it.
- `learn_sup_decoders.py` — trains decoders on a *frozen* encoder for downstream tasks (energy, geometry, contact prediction).


## Geometry refiners

- `learn_geometry_lightning.py` — `GeometryFocusedModule` + `GeometryOnlyDataModule`; geometry-only loop ported from notebook experiments. Head/output construction is flag-driven (`--output-rt/--output-ca-steps/--output-ss/--output-angles`); distogram supervision is decoupled from the contact head via `--use-distogram-loss` (see [[transformer-geometry-distogram-head]]); burial/torsion heads add `--use-burial-loss`, `--use-torsion-bin-loss`, `--use-torsion-angle-loss` (see [[transformer-geometry-burial-torsion-heads]]); a CNN-based AA head adds `--output-aa`/`--use-aa-loss` (see [[transformer-geometry-cnn-aa-head]]).
- `learn_production_geometry_se3_lightning.py` and `learn_production_staged_transformer_geometry.py` — subclass `GeometryFocusedModule` to train SE(3)/staged-transformer refiners on frozen production encoder/decoder outputs.

## SE(3) cache-based experiments

- `train_se3_lightning.py` — cache-only deterministic DDP trainer for a residue SE(3) refiner (resume/warm-start with provenance checks).
- `train_se3_decoder_fusion.py`, `train_distance_restraints.py` — bounded experiments reusing frozen features.
- Support: `se3_cache.py` (verified frozen bundles), `se3_gradient_accumulation.py` (float64 grad sums), `se3_validation.py` (paired evaluation).
