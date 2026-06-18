#!/usr/bin/env bash
set -euo pipefail

REPRO_ROOT="/root/autodl-tmp/drivevla_repro"
REPO_ROOT="${REPRO_ROOT}/repo/DriveVLA-W0"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

export EXP_NAME="${EXP_NAME:-flow_matching_stage2_aligned_10000_bs48_accum2}"
export DATAPATH="${DATAPATH:-${REPRO_ROOT}/data/navsim_emu_vla_256_144_trainval_existing_vq.pkl}"
export MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-${REPRO_ROOT}/checkpoints/Emu3_NuPlan_Pretrain_Cktps}"
export MODEL_CONFIG_PATH="${MODEL_CONFIG_PATH:-${REPO_ROOT}/configs/pi0_fast_video.json}"
export OUTPUT_DIR="${OUTPUT_DIR:-${REPRO_ROOT}/checkpoints/${EXP_NAME}}"
export LOGGING_DIR="${LOGGING_DIR:-${REPRO_ROOT}/logs/${EXP_NAME}}"

export MAX_STEPS="${MAX_STEPS:-10000}"
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-48}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
export ATTN_TYPE="${ATTN_TYPE:-sdpa}"
export WARMUP_STEPS="${WARMUP_STEPS:-50}"
export LOGGING_STEPS="${LOGGING_STEPS:-10}"

# Keep only the latest step checkpoint. The final usable model should be checkpoint-10000.
export SAVE_FINAL_MODEL="${SAVE_FINAL_MODEL:-0}"
export SAVE_STRATEGY="${SAVE_STRATEGY:-steps}"
export SAVE_STEPS="${SAVE_STEPS:-5000}"
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-1}"

exec "${REPO_ROOT}/scripts/scripts_train/train_navsim_flow_matching_local_1gpu.sh"
