#!/usr/bin/env bash
set -euo pipefail

source /root/autodl-tmp/drivevla_repro/setup_env.sh
source /root/autodl-tmp/drivevla_repro/envs/drivevla/bin/activate

TARGET_DIR="${DRIVEVLA_ROOT}/checkpoints/Emu3-VisionTokenizer"
mkdir -p "${TARGET_DIR}"

hf download BAAI/Emu3-VisionTokenizer \
  --local-dir "${TARGET_DIR}" \
  --cache-dir "${HF_HUB_CACHE}"

du -sh "${TARGET_DIR}"
find "${TARGET_DIR}" -maxdepth 2 -type f | sed -n '1,80p'
