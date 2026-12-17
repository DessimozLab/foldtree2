---
type: insight
verified: 2026-12-17
confidence: medium-high
---

# mk2 converter A/B — large win on identical structures/splits

**Experiment**: `gpuq_mk2ab` (mk2-schema half set,
`runs/mk2_ab/ft2_train_half_mk2.h5`) vs `gpuq_p2_rarity` (legacy half set,
`/mnt/data2/datasets/ft2_train_half.h5`). Single-variable comparison
verified three ways:

- yaml diff = dataset path only (both `aa_decoder_hidden_size: 100`, 40
  epochs, `val_seed: 7`, K=40, identical loss weights).
- Split membership **identical at list level**: `_split.json` training
  (9040) and validation (1004) index lists equal; same protocol
  (`notebook_permutation_prefix_rounded_v1`).
- Struct key sets **and order** equal (10,044 keys).

The original mk2ab run died at epoch 25/40 (CUDA OOM vs concurrent aadec);
this verdict is from the clean fresh rerun (2026-12-17 18:36→23:05, exit 0;
stale crashed-run checkpoints quarantined in
`runs/gpuq_mk2ab_oom1541_quarantine/`).

## Results (validation, final epoch unless noted)

| metric | legacy (p2_rarity) | mk2 (mk2ab) | Δ |
|---|---|---|---|
| best_val_loss | 7.0122 | **5.7724** | **−1.240** |
| aa_accuracy | 0.6286 | **0.6601** | +3.1 pp |
| logit_loss | 5.3774 | 4.6305 | −0.747 |
| edge_loss | 0.9547 | 0.8905 | −0.064 |
| aa_loss | 1.3211 | 1.2398 | −0.081 |
| vq_loss | 0.1221 | 0.1096 | −0.012 |
| loss (final) | 7.7753 | 6.8704 | −0.905 |

Every component improved; effect size ~10× the AA-decoder-width experiment
([[aa-decoder-width-150]], which was near-neutral).

## What actually differs in the schemas

mk2 adds node channels absent from legacy (`chi`, `cbcoords`, `burial_bin`,
`bend_bin`, `contact_number`, `global_contacts`, `local_contacts`,
`q_true`, …), drops `edge/res_hbond_res/*`, and reshapes several edge
geometries (backbone attrs (68,12) vs scalar 12; contactPoints 1212 vs 468
edges; window 134 vs 339). Encoder input_dim is data-derived (865 for mk2),
so the A/B bundles schema richness + input capacity — which is precisely the
converter question.

## Bonus: first run with VQ usage diagnostics

mk2ab logged `VQ/*` scalars + `vq_diagnostics.json` every epoch (TB dir
`runs/gpuq_mk2ab_20261217_183635`, knobs in [[vq-anti-collapse-options]]):
effective alphabet **36.31/40** at epoch 39 (H_norm 0.974, top1 7.5%,
rare/zero 0%, 45,200 steps) ≈ legacy prod40's 36.44/40 → the usage-
distribution *shape* is schema-invariant even though all loss metrics moved.

## Caveats + implications

- Single seed; the pre-run queue's Phase A (B6 seed sensitivity, started
  23:08) supplies the noise floor for this recipe. No downstream TCS/root_nr
  eval of the mk2 checkpoints yet.
- **Migration checklist now armed**: the optuna controller's `build_spec`
  still points at legacy `ft2_train_half.h5`. If downstream eval confirms,
  training data should migrate to the mk2 schema (user decision).

**Artifacts**: `runs/gpuq_mk2ab/training_metrics.json`,
`runs/gpuq_mk2ab/checkpoints/`, `runs/ab_logs/gpuq_mk2ab_rerun.log`.
Context: [[recent-work-threads]], [[tcs-noise-and-deltas]],
[[experiment-artifacts]].