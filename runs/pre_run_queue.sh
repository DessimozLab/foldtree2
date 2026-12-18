#!/usr/bin/env bash
# Pre-run check queue — user directive 2026-12-17 (items B6/B7/C11 + D analysis).
# Gated on: A/B trainings finished, screening evals finished, pool h5 reachable
# (symlink /mnt/data2/datasets/foldtree2/structalnfinal.h5 -> /mnt/data1/...),
# GPU1 free.
#
# Phase A  B6 seed sensitivity: seed0+seed1 pipelines (2-parallel, full
#          stages incl. first-ever pool encode ~45.8k structs each), then seed2.
# Phase B  B6 evals on the frozen 25-family cohort (CPU; overlaps seed2 train).
#          Shared output dir: AA computed once, reused via provenance gating.
# Phase C  B7 OAT phase 1 (4x train-only, 10ep) + C11 smoke50 (full stages,
#          12ep, num_embeddings 50), max 2-parallel.
# Phase D  smoke50 eval + D1 code-usage at sizes 10/40/50 + aggregate report.
#
# ETA ~20h wall from gate (GPU-epoch bound: 120ep seeds + 52ep short jobs +
# 4 pool encodes). Trim candidates, in order: OAT phase 1, seed2.
set -uo pipefail
cd /home/dmoi/projects/foldtree2
# conda's activate.d hooks reference unset vars (ADDR2LINE); relax nounset around activation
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
POOL=/mnt/data2/datasets/foldtree2/structalnfinal.h5
KNOBS='{"mafft_maxiterate": 100, "raxml_rate_het": "+I", "raxml_starts": 10, "raxml_seed": 42}'
mkdir -p "$LOG"

log() { echo "[queue $(date '+%F %T')] $*" | tee -a "$LOG/queue.log"; }

log "queue start pid=$$"

# --- Gates ---
while pgrep -f learn_monodecoder >/dev/null 2>&1; do sleep 60; done
log "gate 1: trainings finished"
while pgrep -f remote_runner >/dev/null 2>&1; do sleep 60; done
log "gate 2: eval runners finished"
if [ ! -r "$POOL" ]; then log "FATAL: pool h5 unreadable at $POOL"; exit 1; fi
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 2>/dev/null | tr -d ' ')
  if [ -n "$used" ] && [ "$used" -lt 2000 ]; then break; fi
  sleep 60
done
log "gate 3: GPU1 free; phase A (seed trainings)"

pipeline() { # $1=trial_id $2=root_subdir [pipeline args...]
  local tid=$1 root=$2; shift 2
  $PY -u "$PIPE" --spec "$CK/specs/$tid.json" --gpu 1 --root "$CK/$root" "$@" >> "$LOG/$tid.log" 2>&1
  log "pipeline $tid rc=$?"
}
eval_arm() { # $1=tag $2=methods $3=output_dir $4=bundle_root_subdir (default: $1)
  local root=${4:-$1}
  CUDA_VISIBLE_DEVICES=1 $PY -u "$RUNNER" --plan "$PLAN" \
    --output-dir "$3" --families "@$CK/families25.txt" --methods "$2" \
    --bundle "$CK/$root/$1/bundle" --trial-name "$1" --knobs "$KNOBS" \
    --aggregate --threads 1 >> "$LOG/eval_$1.log" 2>&1
  log "eval $1 methods=$2 rc=$?"
}

# --- Phase A: seed trainings (seed0+seed1 2-parallel, then seed2) ---
pipeline seed0 seeds & P0=$!
sleep 90
pipeline seed1 seeds & P1=$!
wait $P0 $P1
log "seed0/seed1 pipelines done; phase B1 evals while seed2 trains"
pipeline seed2 seeds & P2=$!
sleep 120

# --- Phase B: seed evals (CPU-heavy; small GPU encode bursts) ---
eval_arm seed0 "AA,seed0" "$CK/seed_eval" seeds
eval_arm seed1 "seed1" "$CK/seed_eval" seeds
wait $P2 || log "seed2 pipeline exited nonzero (see $LOG/seed2.log)"
eval_arm seed2 "seed2" "$CK/seed_eval" seeds

# --- Phase C: OAT phase 1 + alphabet smoke (max 2-parallel) ---
log "phase C (OAT phase 1 + smoke50)"
launch2() { # $1=tid $2=root [pipeline args...]
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do sleep 30; done
  pipeline "$1" "$2" "${@:3}" &
  sleep 45
}
launch2 oat_base10   oat --stages train
launch2 oat_edge020  oat --stages train
launch2 oat_logit020 oat --stages train
launch2 oat_x020     oat --stages train
launch2 smoke50      smoke
wait
log "phase C done"

# --- Phase D: smoke50 eval + D1 codebook + aggregate report ---
log "phase D (smoke50 eval + D1 + report)"
eval_arm smoke50 "smoke50" "$CK/smoke_eval" smoke
FAMS12=$(head -12 "$CK/families25.txt" | paste -sd,)
for entry in \
  "base40:runs/optuna_alphabet/base_40ep/bundle" \
  "smoke50:$CK/smoke/smoke50/bundle" \
  "prod40:runs/optuna_alphabet/prod40_bundle"; do
  name=${entry%%:*}; dir=${entry#*:}
  CUDA_VISIBLE_DEVICES=1 $PY -u "$DIAG" --sections d1 --bundle "$dir" \
    --families "$FAMS12" --out "$CK/analysis/d1_$name" \
    --threads 4 --maxiterate 100 >> "$LOG/d1_$name.log" 2>&1
  log "D1 $name rc=$?"
done
CUDA_VISIBLE_DEVICES=1 $PY -u "$ANALYZE" --ck "$CK" >> "$LOG/analyze.log" 2>&1
log "analyze rc=$?"
log "queue complete"