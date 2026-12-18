#!/usr/bin/env bash
# Recovery for pre-run queue failures (queue completed 2026-12-18 19:39, exit 0
# but with rc=1 steps). Root causes:
#   1. eval_arm bundle-path bug: bundles live under $CK/seeds/ and $CK/smoke/
#      subdirs, eval looked for $CK/<tag>/bundle  -> all seed/smoke evals died
#      with FileNotFoundError before doing work (fixed in pre_run_queue.sh).
#   2. oat_base10 OOM'd at epoch 3 under 2-parallel contention on GPU1
#      (3 CUDA procs, ~22.8/23.4 GiB); partial checkpoints quarantined so
#      stage_train does not silently skip the fresh rerun.
#   3. smoke50 (K=50, 12ep) trained fine but encode hit the strict alphabet
#      guard: only 12/50 codes ever observed (eff_alpha 8.7 at ep11, still
#      climbing). Genuine undertraining finding; superseded by k50_40ep
#      (K=50 at the 40ep screening budget) whose encode uses
#      --allow-partial-alphabet so coverage becomes data, not a crash.
#
# Steps: R1 seed evals (CPU; seed0 first for the shared AA cache, then
#       seed1+seed2 parallel) overlapped with R2a oat_base10 fresh 10ep;
#       R2b k50_40ep full stages solo; R2c k50 cohort eval;
#       R3 D1 k50_40ep + analyze rerun.
set -uo pipefail
cd /home/dmoi/projects/foldtree2
# conda's activate.d hooks reference unset vars; relax nounset around activation
set +u
source /home/dmoi/miniforge3/etc/profile.d/conda.sh && conda activate foldtree2
set -u
PY=python
CK=runs/optuna_alphabet/pre_run_checks
LOG=$CK/logs
PIPE=scripts/optuna_alphabet/trial_pipeline.py
RUNNER=scripts/optuna_alphabet/remote_runner.py
ANALYZE=scripts/optuna_alphabet/analyze_pre_run.py
DIAG=scripts/diagnostics_tcs_gap.py
PLAN=runs/optuna_alphabet/local_cohort/plan.json
KNOBS='{"mafft_maxiterate": 100, "raxml_rate_het": "+I", "raxml_starts": 10, "raxml_seed": 42}'
mkdir -p "$LOG"

log() { echo "[recover $(date '+%F %T')] $*" | tee -a "$LOG/recovery.log"; }

pipeline() { # $1=trial_id $2=root_subdir [pipeline args...]
  local tid=$1 root=$2; shift 2
  $PY -u "$PIPE" --spec "$CK/specs/$tid.json" --gpu 1 --root "$CK/$root" "$@" >> "$LOG/$tid.log" 2>&1
  log "pipeline $tid rc=$?"
}

eval_arm() { # $1=tag $2=methods $3=output_dir $4=bundle_root_subdir
  CUDA_VISIBLE_DEVICES=1 $PY -u "$RUNNER" --plan "$PLAN" \
    --output-dir "$3" --families "@$CK/families25.txt" --methods "$2" \
    --bundle "$CK/$4/$1/bundle" --trial-name "$1" --knobs "$KNOBS" \
    --aggregate --threads 1 >> "$LOG/eval_$1.log" 2>&1
  log "eval $1 methods=$2 rc=$?"
}

log "recovery start pid=$$"

# --- provenance: quarantine OOM partial state, snapshot the v1 report ---
if [ -f "$CK/oat/oat_base10/checkpoints/trial_oat_base10_best_encoder.pt" ]; then
  mkdir -p "$CK/oat/oat_base10_oom_quarantine"
  mv "$CK/oat/oat_base10/checkpoints" "$CK/oat/oat_base10_oom_quarantine/checkpoints_ep3"
  [ -f "$CK/oat/oat_base10/train.log" ] && mv "$CK/oat/oat_base10/train.log" "$CK/oat/oat_base10_oom_quarantine/train_oom.log"
  [ -f "$LOG/oat_base10.log" ] && mv "$LOG/oat_base10.log" "$CK/oat/oat_base10_oom_quarantine/queue_oat_base10.log"
  log "quarantined oat_base10 OOM partial checkpoints + logs"
fi
[ -f "$CK/queue_report.md" ] && cp "$CK/queue_report.md" "$CK/queue_report_v1_failedrun.md"

# --- R1 (CPU) + R2a (GPU1): seed evals overlapped with fresh oat_base10 ---
(
  eval_arm seed0 "AA,seed0" "$CK/seed_eval" seeds   # computes shared AA cache
  eval_arm seed1 "seed1" "$CK/seed_eval" seeds &
  eval_arm seed2 "seed2" "$CK/seed_eval" seeds &
  wait
) &
EVL=$!
pipeline oat_base10 oat --stages train &
B=$!
wait $EVL $B
log "R1 seed evals + R2a oat_base10 done"

# --- R2b: K=50 at the 40ep screening budget, solo on GPU1 ---
pipeline k50_40ep smoke
log "R2b k50_40ep done"

# --- R2c: cohort eval of the K=50 bundle (replaces failed smoke50 eval) ---
eval_arm k50_40ep "k50_40ep" "$CK/smoke_eval" smoke

# --- R3: D1 code-usage at K=50 + aggregate report rerun ---
FAMS12=$(head -12 "$CK/families25.txt" | paste -sd,)
CUDA_VISIBLE_DEVICES=1 $PY -u "$DIAG" --sections d1 --bundle "$CK/smoke/k50_40ep/bundle" \
  --families "$FAMS12" --out "$CK/analysis/d1_k50_40ep" \
  --threads 4 --maxiterate 100 >> "$LOG/d1_k50_40ep.log" 2>&1
log "D1 k50_40ep rc=$?"
CUDA_VISIBLE_DEVICES=1 $PY -u "$ANALYZE" --ck "$CK" >> "$LOG/analyze_rerun.log" 2>&1
log "analyze rerun rc=$?"
log "recovery complete"