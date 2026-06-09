#!/usr/bin/env bash
set -euo pipefail

source /root/autodl-tmp/drivevla_repro/setup_env.sh

# The official liyingyan/DriveVLA-W0 repo currently exposes mostly json_output files
# via the Hub API and does not list the required safetensors/pkl files. This
# duplicated repo contains the Stage 2 checkpoints and NAVSIM pkl files.
REPO_ID="${DRIVEVLA_HF_REPO:-huyhung411991/DriveVLA-W0}"
ROOT="/root/autodl-tmp/drivevla_repro"
LOG_DIR="${ROOT}/logs"
CKPT_DIR="${ROOT}/checkpoints"
DATA_DIR="${ROOT}/data"

mkdir -p "${LOG_DIR}" "${CKPT_DIR}" "${DATA_DIR}" "${HF_HOME}" "${HF_HUB_CACHE}"

# Direct Hugging Face access is unstable on this server, so use the mirror by default.
# Comment this line if the mirror is unavailable and direct Hugging Face works better.
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-600}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"

PYTHON="${ROOT}/envs/drivevla/bin/python"
HF_CLI="${ROOT}/envs/drivevla/bin/hf"

if [ ! -x "${PYTHON}" ]; then
  echo "Python env not found at ${PYTHON}" >&2
  exit 1
fi

if [ ! -x "${HF_CLI}" ]; then
  echo "hf CLI not found at ${HF_CLI}" >&2
  exit 1
fi

"${PYTHON}" -m pip show huggingface_hub >/dev/null

retry() {
  local name="$1"
  shift
  local attempts="${HF_DOWNLOAD_ATTEMPTS:-20}"
  local delay="${HF_DOWNLOAD_RETRY_DELAY:-30}"
  local i
  for i in $(seq 1 "${attempts}"); do
    echo "[$(date '+%F %T')] ${name}: attempt ${i}/${attempts}"
    if "$@"; then
      echo "[$(date '+%F %T')] ${name}: done"
      return 0
    fi
    echo "[$(date '+%F %T')] ${name}: failed, retrying in ${delay}s" >&2
    sleep "${delay}"
  done
  echo "[$(date '+%F %T')] ${name}: failed after ${attempts} attempts" >&2
  return 1
}

echo "HF_ENDPOINT=${HF_ENDPOINT}"
echo "REPO_ID=${REPO_ID}"

echo "Downloading Stage 2 checkpoint..."
retry "Stage 2 checkpoint" "${HF_CLI}" download "${REPO_ID}" \
  --include "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/config.json" \
  --include "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/generation_config.json" \
  --include "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/emu3.tiktoken" \
  --include "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/emu3_vision_tokens.txt" \
  --include "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/special_tokens_map.json" \
  --include "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/tokenizer_config.json" \
  --include "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/model.safetensors.index.json" \
  --include "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/model-*.safetensors" \
  --include "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/training_args.bin" \
  --local-dir "${CKPT_DIR}" \
  --cache-dir "${HF_HUB_CACHE}" \
  --max-workers 2

echo "Downloading NuPlan pretrain checkpoints for Stage 2 training..."
retry "NuPlan pretrain checkpoints" "${HF_CLI}" download "${REPO_ID}" \
  --include "Emu3_NuPlan_Pretrain_Cktps/config.json" \
  --include "Emu3_NuPlan_Pretrain_Cktps/generation_config.json" \
  --include "Emu3_NuPlan_Pretrain_Cktps/emu3.tiktoken" \
  --include "Emu3_NuPlan_Pretrain_Cktps/emu3_vision_tokens.txt" \
  --include "Emu3_NuPlan_Pretrain_Cktps/special_tokens_map.json" \
  --include "Emu3_NuPlan_Pretrain_Cktps/tokenizer_config.json" \
  --include "Emu3_NuPlan_Pretrain_Cktps/model.safetensors.index.json" \
  --include "Emu3_NuPlan_Pretrain_Cktps/model-*.safetensors" \
  --include "Emu3_NuPlan_Pretrain_Cktps/training_args.bin" \
  --local-dir "${CKPT_DIR}" \
  --cache-dir "${HF_HUB_CACHE}" \
  --max-workers 2

echo "Downloading NAVSIM pkl files..."
retry "NAVSIM pkl files" "${HF_CLI}" download "${REPO_ID}" \
  --include "navsim_emu_vla_256_144_test_pre_1s.pkl" \
  --include "navsim_emu_vla_256_144_trainval_pre_1s.pkl" \
  --local-dir "${DATA_DIR}" \
  --cache-dir "${HF_HUB_CACHE}" \
  --max-workers 2

echo "Download summary:"
du -sh "${CKPT_DIR}"/* "${DATA_DIR}"/* 2>/dev/null || true
find "${CKPT_DIR}" "${DATA_DIR}" -maxdepth 3 -type f | sed -n '1,120p'
