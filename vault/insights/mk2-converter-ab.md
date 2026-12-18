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
  23:08) supplies the noise floor for this recipe. Downstream eval: see
  the spot-eval section below (added 2026-12-18) — it did **not** confirm.
- **Migration checklist**: user approved migrating the optuna `build_spec`
  to mk2 on 2026-12-18 (commit `6f3743f`) *before* the spot eval returned;
  the eval's negative result means the "if downstream eval confirms"
  condition failed — keep-vs-revert decision reopened (see below).

## Downstream spot eval (2026-12-18): loss gains did NOT propagate to TCS

**Run**: `ft2-mk2-spot-eval` systemd unit, 2h49m, exit 0. Submat compiled
for the mk2 arm against the mk2 pool (`structs_structalign_mk2.h5`; the
865-dim encoder rejects the legacy pool — missing `contact_number` track —
and the mk2 pool shares all 45,853 accessions with it). 25-family cohort,
pinned knobs (m100/+I, 10 starts, seed 42), paired against the same AA
baseline rows. Driver `runs/optuna_alphabet/mk2spot_orchestrator.sh`;
results `runs/optuna_alphabet/mk2spot_eval/spot_comparison.json`.

**Mean deltas vs AA (higher = better; the optuna objective maximizes
exactly this quantity)**:

| metric | mk2 arm | prod40-none ref | Δ |
|---|---|---|---|
| delta_score | −10.2 | −6.2 | −4.0 |
| delta_root_score | −44.44 | −38.04 | −6.4 |
| delta_root_score_nr | −28.44 | −20.04 | −8.4 |

Reference recompute matches the hen_eval-recorded prod40-none values
exactly. Per-family (mk2 vs prod40-none, same AA rows): score 9 win /
15 loss / 1 tie; root 11/14/0; root_nr 10/14/1. Ranges overlap heavily
(−38..12 vs −34..15).

**Verdict**: the −1.24 val-loss / +3.1pp aa-acc gains do not show up
downstream; the aggregate leans slightly negative on all three metrics.
Not decisive on its own (single checkpoint per arm, no noise floor yet —
B6 seed queue still running on legacy, 25 families), but clearly not the
improvement the migration was predicated on.

**Confounds**: the LEG A/B arm (`gpuq_p2_rarity`, 857-dim) cannot be re-run
through the always-mk2 `remote_runner` (policy since Dec 16; the grid/hen
evals predate it), so the comparison is via the shared AA baseline and the
prod40 encoder stands in for legacy (≠ p2_rarity config). The mk2 arm's
submat is compiled from its own tokenizations — part of the delta could be
schema/submat distribution shift rather than encoder quality.

**Artifacts**: `runs/gpuq_mk2ab/training_metrics.json`,
`runs/gpuq_mk2ab/checkpoints/`, `runs/ab_logs/gpuq_mk2ab_rerun.log`.
Context: [[recent-work-threads]], [[tcs-noise-and-deltas]],
[[experiment-artifacts]].