---
type: project
verified: 2026-12-24
confidence: high
---

# tcs-dialin-optuna — TCS-maximizing study (`ft2-tcs-dialin`)

New Optuna study, built 2026-12-24. Launches automatically after the
dial-in chain completes: watcher `runs/optuna_tcs_dialin/start_after_chain.sh`
(chain completion marker → 2-epoch pipeline smoke → detached controller).

## Objective + approved decisions (user, 2026-12-24)

Objective: **maximize mean paired ΔTCS vs AA on the 480-family OMA
benchmark** — every eligible family of the 500-group manifest
(`configs/oma_benchmark_cohort.json`; 480/499 resolvable, 19 identity-
ambiguous per `runs/optuna_alphabet/local_cohort/build_report.json`).
Plan: `runs/optuna_tcs_dialin/oma_cohort/plan.json`, built with
`build_local_cohort.py --stage plan --n-requested 500 --out ...` (the
`--out`/`--n-requested` flags were added 2026-12-24; caches copied from
local_cohort), schema-checked (all PDB paths + lineage invariants pass).

Decisions: **seeded TPE** (4 proven starting points + TPE exploration);
**40 ep + full 480-fam eval per trial** (~11–13 h/trial; eval SE ~±0.4
resolves what the 25-fam grid could not, SE ±1.86); start **after the
dial-in chain**; **hybrid architecture pinned** — pure CNN lost ~19 pp at
full budget (63.86% vs 83.22% val AA), so the 4-epoch CNN win
([[aa-decoder-cnn-vs-transformer]]) does not survive at 40 ep.

## Evidence base (the starting points)

K × MI grid (25-fam cohort, mean ΔTCS vs AA / val AA%):

| K \ miw | 0.0 | 0.1 | 0.25 | 0.5 |
|---|---|---|---|---|
| 40 | −10.2 (66.0) | −4.04 (76.3) | −1.72 (83.8) | −4.56 (46.4) |
| 20 | −10.56 (41.3) | −7.32 (51.0) | −1.52 (60.5) | — |
| 10 | −13.36 (27.8) | −2.2 (—) | **−0.28 (53.5)** | — |

Legacy prod40-none reference −6.2 → best MI arms beat it by +4.5..+5.9.
MI weighting improves **both** AA and TCS (inverted U, peak ~0.25 at every
K); TCS vs AA are near-orthogonal (K10 wins TCS, K40 wins AA). Sources:
`runs/mk2_mi_kgrid_comparison_fixed.json`, `runs/mk2_mi_weight_comparison.json`,
`runs/optuna_alphabet/mk2spot_eval/spot_comparison.json`.

User hypothesis (2026-12-24): smaller alphabets with higher AA-MI may win
on TCS **provided they store a decent amount of structural information**.
Audit trail: per-trial structural attrs (val_edge/logit/vq/ss/angles/aa
loss + best_val_loss) recorded by the controller; the converter-schema
result (loss gains did NOT propagate to TCS alone, [[mk2-converter-ab]])
means MI — not schema richness — is the lever to watch.

Seeds (`runs/optuna_tcs_dialin/starting_points.json`; every non-K/MI knob
pinned to the proven recipe — `runs/aa_recovery_mi025_40ep/training.yaml`,
diff-verified against the k10/k20 arm yamls): SP_K10_MIW025,
SP_K20_MIW025, SP_K40_MIW025, SP_K40_MIW010.

## Search space

num_embeddings {10,20,30,40,50}; token_aa_miweight [0.1, 0.4]; lr
[3e-5, 3e-4] log; commitment [0.3, 1.5]; vqweight [0.05, 0.30];
edge/logit/x [0.02, 0.20]; dropouts [0, 0.05]; fident_thresh [0.20, 0.45];
weight_mode {none, henikoff}. Pinned: hybrid arch, geometry weights 0,
40 ep / seed 0 / val_seed 7, eval m100/+I (B4), tau 0.6, inert submat
knobs (B5a/B5b). Ranges carried from [[optuna-alphabet-search]].

## Infrastructure

- Controller `scripts/optuna_alphabet/tcs_dialin_controller.py`: study
  `ft2-tcs-dialin`, sqlite `runs/optuna_tcs_dialin/optuna.db`; per-trial
  GPU-1 memory gate (≥14 GiB free, 24 h deadline) + startup-OOM retry
  (≤3 attempts, <20 min fail); 8×2 sharded eval; seed_id + structural
  attrs; `--dry-run`/`--report`/`--no-seed`/`--gate-min-free` flags.
- Reuses `trial_pipeline.py` (train→encode→compile→bundle; encode cache
  keyed by sha256(training.yaml) → each trial re-encodes the 45,854-struct
  pool, ~1–2 h GPU) and `remote_runner.py` v11 protocol; AA baseline rows
  provenance-gated per family → computed once, reused by later trials.
- Smoke spec `runs/optuna_tcs_dialin/smoke_spec.json` (2 ep, K10, miw
  0.25, `--stages train`): watcher runs it (≤2 attempts) before launch.
- Ops pattern: absolute env python, no conda activate (set -u safe);
  GPU 0 off-limits (co-tenant basalt); never kill co-tenant.

## Open items

- miw range may sharpen when the chain's K40 mi 0.15/0.2/0.3 arms land
  (study starts after them, so a manual update to starting_points.json /
  define_search_space before launch is still possible).
- `hybrid_seed1_mi025_40ep` (variance bound) died to mid-run co-tenant
  OOM; requeue manually after the chain.
- 16 trials ≈ 1.5–2 weeks at ~11–13 h/trial; controller is resumable
  (optuna sqlite + pipeline stage skips).