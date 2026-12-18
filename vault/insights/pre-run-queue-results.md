---
type: insight
verified: 2026-12-18
confidence: high
---

# Pre-run check queue — results, failure forensics, recovery

`runs/pre_run_queue.sh` (launched 2026-12-17 18:38, gated on mk2 A/B)
completed 2026-12-18 19:39 exit 0 — but with **7 rc=1 steps**. Report:
`runs/optuna_alphabet/pre_run_checks/queue_report.md` (v1 snapshot in
`queue_report_v1_failedrun.md`).

## Verdicts that landed

- **B7 OAT phase 1** (10ep, K=40, val AA-acc proxy): edge020 **0.638**,
  logit020 **0.989**, x020 **0.587**. Base (oat_base10) OOM'd → deltas
  pending recovery rerun. Caveats: `use_uncertainty_weighting: true` means
  the 0.1→0.2 perturbations are partly absorbed by learned weights;
  `aa_accuracy` is per-residue AA *reconstruction* accuracy
  (`compute_aa_reconstruction_accuracy`), not logit-head top-1.
- **C11 alphabet-size code-usage** (D1, 12-family subset):
  K=10/40ep (base_40ep): eff_alphabet **9.35–9.84** (~98% of 10);
  K=40/40ep (prod40): **28.5–36.8** (~85–90% of 40);
  K=50/12ep (smoke50): encode **failed** — see below.
- **B6 seed trainings**: seed0/1/2 all rc=0 (~7 h each, full bundles incl.
  mafftmat). Evals blocked by a path bug (below).

## Failure forensics (3 root causes)

1. **eval_arm bundle-path bug** — `runs/pre_run_queue.sh` looked for
   `$CK/<tag>/bundle`, but `trial_pipeline --root $CK/seeds|smoke` writes
   `$CK/seeds/<tag>/bundle`. All 4 evals died with FileNotFoundError
   before doing work (remote_runner.py:514). Fixed: root-subdir param.
2. **oat_base10 CUDA OOM at epoch 3** — 2-parallel launch put 3 CUDA
   processes on GPU1 (~22.8/23.4 GiB). NOT a GPU0 violation: `--gpu 1`
   maps to `CUDA_VISIBLE_DEVICES=1` with device staying `cuda:0` inside
   (trial_pipeline.py:327-328), so torch's "GPU 0" = physical GPU1.
   Partial checkpoints quarantined (`stage_train` skips when best_*.pt
   exist — a naive rerun would have silently continued from ep3).
3. **smoke50 strict-alphabet crash** — K=50 @ 12ep genuinely undertrained:
   VQ eff_alpha climbed 2.15→8.72 over 12 epochs (still rising, rare=0.70,
   top5=0.78); the pool encode observed only **12/50 codes**, and
   `build_char_set` raises unless *every* codebook state appears. This is
   a real screening finding (larger K needs more steps or anti-collapse
   help), not a bug.

## Fixes + recovery (bash-88, launched 19:44)

- `foldtree2/makesubmat.py`: new opt-in `--allow-partial-alphabet` —
  missing codes → warning + `alphabet_coverage` in the metrics JSON;
  extra codes outside the codebook still always raise; strict default
  unchanged (commit e8e38d7). Wired through `trial_pipeline` SUBMAT_FLAG.
- `runs/pre_run_queue.sh`: eval_arm root-subdir fix; `specs/k50_40ep.json`
  (K=50 @ 40ep screening budget, lenient encode); `runs/pre_run_recovery.sh`
  (commit 034d183): R1 seed evals (seed0 first for shared AA cache, then
  seed1+2 parallel) ∥ R2a oat_base10 fresh → R2b k50_40ep solo → R2c k50
  cohort eval → R3 D1 k50 + analyze rerun. ETA ~04:00 Dec 19.
- GPU1 shared with `mk2_alpha10` (parallel session, 40ep K=10 mk2, ETA
  ~00:20) during base10/k50 overlap; peak est. ~15-17/24 GiB — within the
  2-parallel envelope that seed0+seed1 used safely (16.9 GiB).

## Implication for the big `ft2-alphabet-screen` run

K=50 coverage at 40ep is unresolved until k50_40ep lands. If its encode
shows <50/50 observed codes, screening trials at large K must either use
`--allow-partial-alphabet` (coverage becomes data) or apply anti-collapse
knobs ([[vq-anti-collapse-options]]) — the strict guard stays the
production default.

Context: [[recent-work-threads]], [[mk2-converter-ab]],
[[experiment-artifacts]].