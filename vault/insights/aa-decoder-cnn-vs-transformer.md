---
type: insight
verified: 2026-12-22
confidence: medium-high
---

# AA decoder type — local CNN beats global transformer (+7.6 pp)

**Experiment**: monodecoder AA-decoder ablation (`foldtree2/learn_monodecoder.py`,
`--aa-task {transformer,cnn}`), all 4 epochs on `structs_training_mk2.h5`,
identical base config (xweight/edgeweight/logitweight 0.1, vqweight 0.005,
hidden 150, batch 5, grad-accum 4, `val_seed 42`). Run by
`runs/queue_arch_experiment.sh` (archA/archB) + `runs/run_archC_alltransformer.sh`
(archC); baseline `runs/aa_tuning/t0_ref.json`.

| run | AA decoder | pairwise contacts | frame losses | val aa_acc |
|---|---|---|---|---|
| t0_ref | Transformer | CNN (BCE+disto) | full | 0.1753 |
| archA_cnn_tfcontacts | **CNN** | Transformer disto | full | **0.2225** |
| archB_distogram_only | **CNN** | Transformer disto | off (disto-only) | **0.2344** |
| archC_alltransformer | Transformer | Transformer disto | full | 0.1466 |

**Clean ablation (archA vs archC)**: pairwise contacts (transformer 8-bin
distogram via `--transformer-contacts`, geometry_cnn skipped) and losses
(fape/lddt/delta @0.1) held identical; only the AA decoder differs. CNN
(local, RF≈7 from kernel `[3,3,3]`) **0.2225** vs transformer (global
attention) **0.1466** → **+7.6 pp for the local CNN decoder**.

**Reading**: the AA *decoder type* is the dominant lever for AA accuracy —
far larger than the contact mechanism (archC 0.1466 vs t0_ref 0.1753, ≈ −2.9 pp
for transformer-distogram vs CNN contacts under a fixed transformer AA). This
**refutes** the working hypothesis that "local info is not enough to get amino
acids correctly": the local CNN decoder substantially *beat* the global
transformer. Best config = archB (CNN AA + transformer-distogram contacts +
distogram-only geometry) at 0.2344.

**Candidate explanations for local winning** (unverified): transformer AA may
be underfitting at 4 epochs (more params, slower to optimize); AA identity may
be largely local (secondary-structure / packing context within RF≈7), with
global attention adding noise; the VQ token bottleneck may already carry global
context, leaving the AA decoder a local-refinement job.

**Caveats**: single seed (`val_seed 42`), 4-epoch budget — "CNN > transformer"
is robust *at this budget*, not necessarily at convergence; archA-vs-archB
(1.2 pp) is within noise; `best_val_loss` does **not** track AA accuracy
(archC had the lowest total loss, 8.47, but the worst AA) — rank on val
`aa_accuracy`. Frame geometry (fape/lddt/delta) is comparable across the
full-loss runs (~4.47 / 0.63 / 4.02).

**Artifacts**: `runs/arch_experiment/{archA_cnn_tfcontacts,archB_distogram_only,archC_alltransformer}.json`,
`runs/aa_tuning/t0_ref.json`. New default-off flags: `--aa-task cnn`,
`--transformer-contacts`, `--distogram-only-geometry` (`learn_monodecoder.py`)
+ missing-`edge_probs` guard in `recon_loss_diag`
(`foldtree2/src/losses/losses.py`). Context: [[aa-decoder-width-150]],
[[transformer-geometry-distogram-head]], [[transformer-geometry-cnn-aa-head]],
[[recent-work-threads]].
