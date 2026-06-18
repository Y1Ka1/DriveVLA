#!/usr/bin/env bash
set -euo pipefail

REPRO_ROOT="/root/autodl-tmp/drivevla_repro"
EXP_NAME="${EXP_NAME:-flow_matching_stage2_aligned_10000_bs32_accum3}"
LOG_PATH="${REPRO_ROOT}/logs/${EXP_NAME}.direct.log"
PID_PATH="${REPRO_ROOT}/logs/${EXP_NAME}.direct.pid"

mkdir -p "${REPRO_ROOT}/logs"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ "${OMP_NUM_THREADS:-}" == "0" || -z "${OMP_NUM_THREADS:-}" ]]; then
  export OMP_NUM_THREADS=8
fi
if [[ "${MKL_NUM_THREADS:-}" == "0" || -z "${MKL_NUM_THREADS:-}" ]]; then
  export MKL_NUM_THREADS=8
fi
export EXP_NAME
export OUTPUT_DIR="${OUTPUT_DIR:-${REPRO_ROOT}/checkpoints/${EXP_NAME}}"
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-32}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-3}"

nohup "${REPRO_ROOT}/scripts/run_stage2_flow_matching_aligned_10000_1gpu_direct.sh" > "${LOG_PATH}" 2>&1 &
echo $! > "${PID_PATH}"
echo "started pid=$(cat "${PID_PATH}") log=${LOG_PATH}"
