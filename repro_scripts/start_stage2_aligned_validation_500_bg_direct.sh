#!/usr/bin/env bash
set -euo pipefail

REPRO_ROOT="/root/autodl-tmp/drivevla_repro"
EXP_NAME="${EXP_NAME:-flow_matching_stage2_aligned_validation_500_bs32_accum3}"
LOG_PATH="${REPRO_ROOT}/logs/${EXP_NAME}.direct.log"
PID_PATH="${REPRO_ROOT}/logs/${EXP_NAME}.direct.pid"

mkdir -p "${REPRO_ROOT}/logs"

if [[ "${OMP_NUM_THREADS:-}" == "0" || -z "${OMP_NUM_THREADS:-}" ]]; then
  export OMP_NUM_THREADS=8
fi
if [[ "${MKL_NUM_THREADS:-}" == "0" || -z "${MKL_NUM_THREADS:-}" ]]; then
  export MKL_NUM_THREADS=8
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export EXP_NAME
export OUTPUT_DIR="${OUTPUT_DIR:-${REPRO_ROOT}/checkpoints/${EXP_NAME}}"
export LOGGING_DIR="${LOGGING_DIR:-${REPRO_ROOT}/logs/${EXP_NAME}}"
export MAX_STEPS="${MAX_STEPS:-500}"
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-32}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-3}"
export LOGGING_STEPS="${LOGGING_STEPS:-10}"

# For short validation runs, save only the final model directory and skip
# intermediate Trainer checkpoints that include a large optimizer.pt.
export SAVE_STRATEGY="${SAVE_STRATEGY:-no}"
export SAVE_FINAL_MODEL="${SAVE_FINAL_MODEL:-1}"

rm -f "${LOG_PATH}" "${PID_PATH}"
setsid "${REPRO_ROOT}/scripts/run_stage2_flow_matching_aligned_10000_1gpu_direct.sh" > "${LOG_PATH}" 2>&1 < /dev/null &
echo $! > "${PID_PATH}"
echo "started pid=$(cat "${PID_PATH}") log=${LOG_PATH} output=${OUTPUT_DIR}"
