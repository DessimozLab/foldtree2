#!/usr/bin/env bash
# mk2ab rerun chain (v2, user directive 2026-12-17 evening: resume the
# crashed job NOW). The original gpuq_mk2ab died at epoch 25/40 with a CUDA
# OOM on GPU1 (mk2 schema footprint ~13-15 GiB stacked on aadec150's
# ~9-11 GiB). learn_monodecoder has no resume support (weights-only
# 10-epoch checkpoints, no optimizer state) -> clean full 40-epoch rerun.
#
# Ordering: wait for aadec150 to finish (GPU1 must be clear), preflight,
# launch mk2 SOLO on GPU1, verify it is alive, then restart the pre-run
# queue (its gate holds while mk2 runs). The pre-run queue was stopped for
# the user-approved flip; nothing was lost (it was still gated).
# NOTE: conda activate must run without `set -u` (activate.d hooks
# reference unset ADDR2LINE).
cd /home/dmoi/projects/foldtree2
LOG=runs/ab_logs/gpuq_mk2ab_rerun_queue.log
echo "[mk2-chain] $(date '+%F %T') armed (v2); waiting for aadec150 to finish" >> "$LOG"
while pgrep -f "runs/gpuq_aadec150/training.yaml" >/dev/null 2>&1; do sleep 10; done
echo "[mk2-chain] $(date '+%F %T') aadec150 gone; 30s GPU-release grace" >> "$LOG"
sleep 30
source /home/dmoi/miniforge3/etc/profile.d/conda.sh
conda activate foldtree2
# NOTE 2026-12-17: removed `export CUDA_VISIBLE_DEVICES=1` — training.yaml pins
# device cuda:1; masking makes 'cuda:1' invalid and preflight exits 1 silently.
# GPU1 exclusivity comes from the config + the aadec-completion gate, not masking.
echo "[mk2-chain] $(date '+%F %T') preflight" >> "$LOG"
if ! python -m foldtree2.learn_monodecoder --config runs/gpuq_mk2ab/training.yaml \
    --preflight-only > runs/ab_logs/gpuq_mk2ab_rerun_preflight.log 2>&1; then
  echo "[mk2-chain] $(date '+%F %T') PREFLIGHT_FAILED (runs/ab_logs/gpuq_mk2ab_rerun_preflight.log)" >> "$LOG"
  exit 1
fi
echo "[mk2-chain] $(date '+%F %T') LAUNCH rerun (solo GPU1, 40 epochs)" >> "$LOG"
python -u -m foldtree2.learn_monodecoder --config runs/gpuq_mk2ab/training.yaml \
  > runs/ab_logs/gpuq_mk2ab_rerun.log 2>&1 &
MK2_PID=$!
sleep 20
if ! kill -0 "$MK2_PID" 2>/dev/null; then
  echo "[mk2-chain] $(date '+%F %T') MK2_DIED_EARLY; log tail:" >> "$LOG"
  tail -5 runs/ab_logs/gpuq_mk2ab_rerun.log >> "$LOG"
  wait "$MK2_PID"; exit 1
fi
echo "[mk2-chain] $(date '+%F %T') mk2 alive (pid $MK2_PID); restarting pre-run queue (gate holds while mk2 runs)" >> "$LOG"
nohup bash runs/pre_run_queue.sh >> runs/optuna_alphabet/pre_run_checks/logs/queue.log 2>&1 &
echo "[mk2-chain] $(date '+%F %T') queue restarted pid=$!" >> "$LOG"
wait "$MK2_PID"
rc=$?
echo "[mk2-chain] $(date '+%F %T') RERUN_DONE rc=$rc" >> "$LOG"
exit $rc
