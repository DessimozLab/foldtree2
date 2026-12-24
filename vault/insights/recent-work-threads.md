---
type: insight
verified: 2026-12-24
confidence: high
---

# recent-work-threads

Active FoldTree2 work threads, from `git log` (commits 2026-12-15 → 2026-12-17) and working-tree state. Layout: [[repo-layout]].

## Threads (all 2026-12-16/17)

1. **Optuna HPO search** — dominant thread. `scripts/optuna_alphabet/` (`optuna_controller.py`, `build_pre_run_specs.py`, `remote_runner.py`, `trial_pipeline.py`). Recent: alphabet-size knob search; eval protocol pinned (m100/+I, `henikoff_tau=0.6`, pre-run B4/B5a); submat-knob OAT screen; B6 seed sensitivity + B7 loss-weight OAT + C11 alphabet smoke; pre-run queue shell hardening.
2. **Stratified CATH+OMA cohort** — `scripts/optuna_alphabet/build_stratified_cohort.py`: 200 families (100 CATH + 100 OMA HOG, divergence-quartiled) for family-sharded remote eval. Was untracked earlier on 2026-12-17 but committed mid-session as `a5ab0b3`.
3. **mk2 data-schema / decoder experiments** — schema in mk2 h5, fork-safe mk2 reader + parity tests, D3 Tier-1/2 flag-gated chi/CB + bond channel recovery, half-set subset builder for converter A/B.
4. **Legacy checkpoint compat** — `44a9fa2` fixes encoder pickle loading for checkpoints predating `5e95539`.
5. **Throughput** — dataloader fixes (persistent workers, parallel val, pin_memory on `cuda:N`).

Working tree at verification: modified `.gitignore`, untracked `scripts/vault-search` + `vault/` (vault tooling landing). Earlier SE(3)/geometry and ARPIP threads (`bd73b07`–`8876359`) look concluded into docs.

## 2026-12-17 late-session update

1. **B5b pruning landed** (`d631f5b`): OAT submat screen (6 arms × 25
   families) + paired bootstrap vs the none anchor — `pair_row`, `bg_mode`,
   `scaling_factor` pinned inert; `fident_thresh` + `weight_mode` kept.
   Method + gotchas in [[tcs-noise-and-deltas]]; overview in
   [[optuna-alphabet-search]].
2. **Cohort decisions finalized**: copy the 200 v11 families from Curnagl;
   full cohort per trial with 8-shard family eval + quartile/dataset
   breakdown attrs. **Blocked by cluster admin lockout** ("temporarily
   disabled due to Linux security concerns" SSH banner, 2026-12-17) —
   watcher `runs/cluster_access_watch.sh` polls every 6 h and reports on
   restore; user approved a dedicated SSH key for post-restore rsync.
3. **Pre-run queue + mk2 rerun ordering flipped** (user directive,
   2026-12-17 evening): the original mk2ab died at epoch 25/40 (CUDA OOM,
   mk2 schema ~13-15 GiB stacked on aadec ~9-11 GiB); no resume support →
   clean 40-epoch rerun. `runs/mk2_rerun_chain.sh` (v2, `c4cf0af`) waits
   for aadec150 to finish, launches mk2 SOLO on GPU1, then autonomously
   restarts `runs/pre_run_queue.sh` (gate holds while mk2 runs).
   Consequence: mk2 A/B verdict ~2026-12-18 morning; queue report
   (`queue_report.md`: B6 seeds, B7 loss OAT, C11 smoke) ~2026-12-19
   evening.

## 2026-12-17 night update

1. **VQ anti-collapse + usage diagnostics landed** (`2886b08` code,
   `104815f` vault): opt-in init/reset/anneal/cosine knobs (defaults
   historically exact, 22 tests) + per-epoch `VQ/*` TB scalars and
   `vq_diagnostics.json`. Details: [[vq-anti-collapse-options]].
2. **aadec150 finished** (18:28, exit 0): width-150 verdict mixed/near-
   neutral → [[aa-decoder-width-150]].
3. **mk2 rerun chain preflight failed** (18:28) — two stacked causes:
   (a) `learn_monodecoder` auto-resumes from `<output>/checkpoints/*_best_*.pt`
   via `torch.load(weights_only=False)` (bypasses `__init__`), so the crashed
   run's pre-anti-collapse pickle lacked the new quantizer attrs →
   AttributeError in forward; fixed with class-level fallback attrs
   (`47a9bdc`, protects old-checkpoint eval paths too). (b) chain script's
   `CUDA_VISIBLE_DEVICES=1` masking made the yaml's `cuda:1` invalid (patched).
   Stale ckpts quarantined to `runs/gpuq_mk2ab_oom1541_quarantine/` (local);
   mk2 relaunched manually **fresh** 18:36 (ETA ~00:30), pre-run queue
   launched 18:38 and gating on mk2 as designed.
4. **mk2 A/B verdict: large win** (rerun exit 0 at 23:05, 4.5 h). Identical
   structures/splits verified; best_val 7.012→5.772, aa_acc 0.629→0.660,
   all components improved. First run with VQ diagnostics (eff. alphabet
   36.31/40 ≈ legacy 36.44). Details + migration implications:
   [[mk2-converter-ab]]. Pre-run queue passed all gates 23:08 and is in
   Phase A (seed0/seed1 trainings, 2-parallel).
5. **Pre-run queue completed Dec 18 19:39** (exit 0, 7 rc=1 steps): B6
   seed trainings OK but evals hit a bundle-path bug; B7 OAT base OOM'd
   under 2-parallel contention (edge/logit/x variants landed: 0.638/0.989/
   0.587); C11 K=50@12ep genuinely undertrained (12/50 codes observed,
   strict-alphabet crash). Fixes: makesubmat `--allow-partial-alphabet`,
   eval path fix, k50_40ep spec; recovery orchestrator launched 19:44.
   Full forensics: [[pre-run-queue-results]].

## 2026-12-22 update

1. **AA-weight tuning (T0–T3) + architecture ablation (archA/B/C) complete.**
   Tuning: AA-first curriculum (T2) won val AA (0.1806); naive `--xweight 1.0`
   (T1) and frame-off (T3) did not help. Architecture ablation (single-variable,
   4 epochs): **local CNN AA decoder beats global transformer AA by +7.6 pp**
   (0.2225 vs 0.1466 with contacts + losses held fixed), refuting the "local
   info is insufficient for AA" hypothesis; best config is CNN AA +
   transformer-distogram contacts + distogram-only geometry (0.2344). Details:
   [[aa-decoder-cnn-vs-transformer]]. New default-off flags: `--aa-task cnn`,
   `--transformer-contacts`, `--distogram-only-geometry` in
   `learn_monodecoder.py` + missing-`edge_probs` guard in `recon_loss_diag`
   (`foldtree2/src/losses/losses.py`). GPU 1 idle after archC; production
   matrix (4×20 ep) still parked pending AA-direction decision.

## 2026-12-23 update

1. **AA-accuracy recovery: known-good ceiling reproduced.**
   `runs/aa_recovery_mi025_40ep/` replicates `mk2_mi_w025` (hybrid sequence
   decoder = transformer backbone + CNN AA head + XSA — *not* the pure
   `--aa-task cnn` branch; `token_aa_miweight` 0.25, `vqweight` 0.15, 40 ep,
   batch 8, `ft2_train_half_mk2.h5`): **val AA 83.22%** vs historical
   83.75% (Δ0.5 pp, single seed, val_seed 7). Trajectory: 39% @ep1 → 78%
   @ep20 → 81–87% plateau over ep29–40 (peak 86.8% @ep38; the reported
   83.22% is the best-val-loss checkpoint). Confirms the recent 4-epoch
   tuning/arch runs (14–23%) measured the undertrained ceiling, not a
   regression, and that the fork reproduces historical numbers.
2. **Ops gotchas from the shared-GPU-1 saga** (three days, two OOMs, one
   script bug): (a) launch scripts must not use `set -u` — conda activate
   hooks reference unset vars (`ADDR2LINE` in `activate-binutils_linux-64.sh`)
   and die before python starts; (b) reusable GPU-gated watcher pattern at
   `runs/aa_recovery_mi025_40ep/watch_gpu_and_launch.sh`: poll nvidia-smi
   free memory, launch at ≥14 GiB, bounded retry (fail <20 min in = startup
   OOM from co-tenant ramp → re-wait; ≤3 attempts), never touch GPU 0;
   (c) co-tenant foldtree2 jobs on GPU 1 oscillate 8–20 GiB — a run that
   OOMs at ~3 GiB allocated is contention, not config.

## 2026-12-24 update

1. **Dial-in chain verdicts so far.** `pure_cnn_mi025_40ep`: val AA
   63.86% (7 h) vs hybrid 83.22% — the 4-epoch CNN advantage
   ([[aa-decoder-cnn-vs-transformer]]) does NOT survive at 40 ep; hybrid
   (transformer backbone + CNN AA head + XSA) is the pinned study
   architecture. `hybrid_seed1_mi025_40ep` FAILED at 5 h: co-tenant ramp
   squeezed GPU memory mid-run (contention, not config) — requeue
   candidate for the variance bound. mi 0.15/0.2/0.3 arms gated on GPU 1.
2. **TCS dial-in study built + armed** (user-approved 2026-12-24):
   [[tcs-dialin-optuna]] — seeded TPE over the K × MI evidence, 480-fam
   OMA cohort (plan built + schema-checked), 40 ep + full eval per trial,
   watcher `runs/optuna_tcs_dialin/start_after_chain.sh` launches after
   the chain marker (smoke-gated, controller detached).