#!/usr/bin/env bash
set -euo pipefail

source /root/autodl-tmp/drivevla_repro/setup_env.sh
source /root/autodl-tmp/drivevla_repro/envs/drivevla/bin/activate

REPO_ROOT="${DRIVEVLA_ROOT}/repo/DriveVLA-W0"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

SPLIT="${SPLIT:-test}"
RANK="${RANK:-0}"
WORLD_SIZE="${WORLD_SIZE:-1}"
MODEL_HUB="${MODEL_HUB:-${DRIVEVLA_ROOT}/checkpoints/Emu3-VisionTokenizer}"
VIDEO_ROOT="${VIDEO_ROOT:-${DRIVEVLA_ROOT}/data/navsim/sensor_blobs/${SPLIT}}"
VIDEO_CODES_SAVE="${VIDEO_CODES_SAVE:-${DRIVEVLA_ROOT}/data/navsim/processed_data/${SPLIT}_vq_codes_256_144}"
VIDEO_RECON_SAVE="${VIDEO_RECON_SAVE:-${DRIVEVLA_ROOT}/data/navsim/processed_data/recon_${SPLIT}}"

python models/tokenizer/emu3_tokenizer_navsim_local.py \
  --model-hub "${MODEL_HUB}" \
  --video-root "${VIDEO_ROOT}" \
  --video-codes-save "${VIDEO_CODES_SAVE}" \
  --video-recon-save "${VIDEO_RECON_SAVE}" \
  --rank "${RANK}" \
  --world-size "${WORLD_SIZE}" \
  --size 256 144 \
  --interval 1

