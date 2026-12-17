#!/usr/bin/env bash
# mk2ab rerun chain: the original gpuq_mk2ab died at epoch 25/40 with a
# CUDA OOM on GPU1 (mk2 schema footprint ~13-15 GiB stacked on aadec150's
# ~9-11 GiB; no resume support in learn_monodecoder -> full 40-epoch rerun).
# Priority: the B6/B7/C11 pre-run queue (user directive: B/C before the big
# optuna run) keeps GPU1 tonight; this chain waits for pre_run_queue.sh to
# exit, then reruns mk2 solo on GPU1. NOTE: conda activate must run without
# `set -u` (activate.d hooks reference unset ADDR2LINE).
cd /home/dmoi/projects/foldtree2
LOG=runs/ab_logs/gpuq_mk2ab_rerun_queue.log
echo "[mk2-chain] $(date '+%F %T') armed; waiting for pre_run_queue.sh" >> "$LOG"
while pgrep -f "bash runs/pre_run_queue.sh" >/dev/null 2>&1; do sleep 300; done
echo "[mk2-chain] $(date '+%F %T') queue gone; waiting for stray trainings/evals" >> "$LOG"
while pgrep -f learn_monodecoder >/dev/null 2>&1 || pgrep -f remote_runner >/dev/null 2>&1; do sleep 120; done
source /home/dmoi/miniforge3/etc/profile.d/conda.sh
conda activate foldtree2
export CUDA_VISIBLE_DEVICES=1
echo "[mk2-chain] $(date '+%F %T') preflight" >> "$LOG"
if ! python -m foldtree2.learn_monodecoder --config runs/gpuq_mk2ab/training.yaml \
    --preflight-only > runs/ab_logs/gpuq_mk2ab_rerun_preflight.log 2>&1; then
  echo "[mk2-chain] $(date '+%F %T') PREFLIGHT_FAILED (runs/ab_logs/gpuq_mk2ab_rerun_preflight.log)" >> "$LOG"
  exit 1
fi
echo "[mk2-chain] $(date '+%F %T') LAUNCH rerun (solo GPU1, 40 epochs)" >> "$LOG"
python -u -m foldtree2.learn_monodecoder --config runs/gpuq_mk2ab/training.yaml \
  > runs/ab_logs/gpuq_mk2ab_rerun.log 2>&1
rc=$?
echo "[mk2-chain] $(date '+%F %T') RERUN_DONE rc=$rc" >> "$LOG"
exit $rc
