---
type: insight
verified: 2026-12-17
confidence: medium
---

# AA decoder width 150 vs 100 — mixed, near-neutral verdict

**Experiment**: `gpuq_aadec150` vs `gpuq_p2_rarity` — yaml diff is exactly one
variable: `aa_decoder_hidden_size: 150` vs `100`. Same dataset
(`/mnt/data2/datasets/ft2_train_half.h5`), 40 epochs, `val_seed: 7`,
`num_embeddings: 40`, full validation (1004 samples). Both runs finished
exit=0 on 2026-12-17 (orchestrator: `runs/gpu_queue_ab.sh`).

**Results** (validation component metrics at the final epoch;
`best_val_loss` = min over epochs):

| metric | w=100 (p2_rarity) | w=150 (aadec150) | Δ (150−100) |
|---|---|---|---|
| best_val_loss | 7.0122 | 6.8879 | −0.124 |
| aa_loss | 1.3211 | 1.4572 | +0.136 |
| aa_accuracy | 0.6286 | 0.5994 | −0.029 |
| logit_loss | 5.3774 | 5.2735 | −0.104 |
| vq_loss | 0.1221 | 0.0843 | −0.038 |
| edge_loss | 0.9547 | 0.9594 | +0.005 |
| loss (final) | 7.7753 | 7.7743 | −0.001 |

**Reading**: the total-val-loss advantage comes from logit+vq, **not** from
the AA branch — the AA branch itself got worse (both loss and accuracy).
Final-epoch totals are essentially identical. Width 150 added capacity that
did not translate into better amino-acid prediction.

**Caveats**: single seed pair; final-epoch component metrics are noisy;
the best-epoch decomposition was not saved; no downstream TCS/root_nr eval
yet. Treat as "no evidence width is a lever" rather than a firm negative —
a real verdict needs seeds + downstream eval.

**Artifacts**: `runs/gpuq_aadec150/training_metrics.json`,
`runs/gpuq_p2_rarity/training_metrics.json`. Context:
[[tcs-noise-and-deltas]], [[experiment-artifacts]], [[recent-work-threads]].