#!/usr/bin/env bash
set -euo pipefail

source /root/autodl-tmp/drivevla_repro/setup_env.sh
source /root/autodl-tmp/drivevla_repro/envs/drivevla/bin/activate

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python /root/autodl-tmp/drivevla_repro/scripts/generate_missing_vq_from_manifest.py \
  --manifest "${MANIFEST:-/root/autodl-tmp/drivevla_repro/logs/missing_vq_repair/missing_vq_raw_available.tsv}" \
  --model-hub "${MODEL_HUB:-/root/autodl-tmp/drivevla_repro/checkpoints/Emu3-VisionTokenizer}" \
  --batch-size "${BATCH_SIZE:-8}" \
  ${LIMIT:+--limit "${LIMIT}"}
