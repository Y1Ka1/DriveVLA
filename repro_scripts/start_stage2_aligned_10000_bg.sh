#!/usr/bin/env bash
set -euo pipefail

REPRO_ROOT="/root/autodl-tmp/drivevla_repro"
LOG_PATH="${REPRO_ROOT}/logs/flow_matching_stage2_aligned_10000_bs32_accum3.nohup.log"
PID_PATH="${REPRO_ROOT}/logs/flow_matching_stage2_aligned_10000_bs32_accum3.pid"

mkdir -p "${REPRO_ROOT}/logs"

# The base environment may set these to 0, which makes libgomp warn and can
# stall initialization in detached runs.
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="8"
export MKL_NUM_THREADS="8"
export EXP_NAME="${EXP_NAME:-flow_matching_stage2_aligned_10000_bs32_accum3}"
export OUTPUT_DIR="${OUTPUT_DIR:-${REPRO_ROOT}/checkpoints/flow_matching_stage2_aligned_10000_bs32_accum3}"
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-32}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-3}"

nohup "${REPRO_ROOT}/scripts/run_stage2_flow_matching_aligned_10000_1gpu.sh" > "${LOG_PATH}" 2>&1 &
echo $! > "${PID_PATH}"
echo "started pid=$(cat "${PID_PATH}") log=${LOG_PATH}"
