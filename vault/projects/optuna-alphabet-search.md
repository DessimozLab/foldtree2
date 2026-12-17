---
type: project
verified: 2026-12-17
confidence: high
---

# optuna-alphabet-search

Optuna study `ft2-alphabet-screen`: search FoldTree2 learned-alphabet
configurations under the objective **mean paired ΔTCS vs AA** (higher
better). Controller `scripts/optuna_alphabet/optuna_controller.py`;
trial pipeline `scripts/optuna_alphabet/trial_pipeline.py` (train on half
set → encode 45,854-structure pool → compile submat → bundle); sqlite
`runs/optuna_alphabet/optuna.db`.

## Search space (2026-12-17 state)

- `num_embeddings`: categorical {10,20,30,40,50} (bench-v11 anchors).
- Training knobs via TPE: lr, commitment, vqweight, edge/logit/x weights,
  dropouts; geometry weights pinned 0.0 (user directive).
- Submat: **`fident_thresh` 0.20–0.45 + `weight_mode` {none,henikoff}
  only**; `henikoff_tau`=0.6 (B5a) and `pair_row`/`bg_mode`/
  `scaling_factor` (B5b) pinned inert after OAT screens — rationale and
  evidence in [[tcs-noise-and-deltas]].
- Eval pinned `+I`/m100 (B4) so the objective is a pure model comparison.

## Evaluation cohort (2026-12-17 redesign)

Stratified **CATH+OMA 200-family cohort** (100+100; 25 per dataset ×
divergence-quartile cell; the bench-v11 families; manifest
`runs/optuna_alphabet/bench/bench_manifest.csv`). Full cohort per trial,
family-sharded across 8 concurrent runner processes (`FT2_EVAL_SHARDS` /
`FT2_EVAL_THREADS` env), per-quartile/per-dataset breakdowns recorded as
trial user attrs. Builder `scripts/optuna_alphabet/build_stratified_cohort.py`
(data landing `runs/optuna_alphabet/stratified_cohort/family_data/<fid>/`;
includes `--stage leakage` pool cross-check). Legacy sorted-25
marker-gene slice (`runs/optuna_alphabet/local_cohort/`) frozen as a
one-time reference. Cohort data copy from Curnagl was blocked 2026-12-17
by an admin lockout; see [[recent-work-threads]].

## Fixed screening recipe and pre-run checks

lr 1e-4, commitment 0.9, vqweight 0.15, edge/logit/x 0.1, dropouts 0.01,
40 epochs; submat defaults fident 0.3/first/none/tau 0.6/accession/1.0.
Pre-run checks (B6 seed sensitivity, B7 loss-weight OAT, C11 alphabet
smoke) run from `runs/pre_run_queue.sh` (gated queue) with analysis
`scripts/optuna_alphabet/analyze_pre_run.py` → `queue_report.md`.
External anchors: `runs/optuna_alphabet/bench/benchmark_scores_v11.csv`
(13 methods × 200 families, topology-agreement scale, incl. FT2_10..50).