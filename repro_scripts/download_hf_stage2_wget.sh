#!/usr/bin/env bash
set -euo pipefail

source /root/autodl-tmp/drivevla_repro/setup_env.sh

# The official liyingyan/DriveVLA-W0 repo currently does not expose the required
# safetensors/pkl files through the Hub API. This repo is duplicated from it and
# contains the Stage 2 checkpoints and NAVSIM pkl files.
REPO_ID="${DRIVEVLA_HF_REPO:-huyhung411991/DriveVLA-W0}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
ROOT="/root/autodl-tmp/drivevla_repro"
CKPT_DIR="${ROOT}/checkpoints"
DATA_DIR="${ROOT}/data"
LOG_DIR="${ROOT}/logs"

mkdir -p "${CKPT_DIR}" "${DATA_DIR}" "${LOG_DIR}"

download_one() {
  local repo_file="$1"
  local local_root="$2"
  local out_path="${local_root}/${repo_file}"
  local url="${HF_ENDPOINT}/${REPO_ID}/resolve/main/${repo_file}"

  mkdir -p "$(dirname "${out_path}")"
  echo "[$(date '+%F %T')] downloading ${repo_file}"
  echo "  -> ${out_path}"

  # -c enables resume. Git-LFS files are served via redirects; wget follows them
  # and retries transient network failures without involving the hf/httpx stack.
  wget -c \
    --tries=0 \
    --timeout=120 \
    --read-timeout=120 \
    --waitretry=10 \
    --retry-connrefused \
    --no-verbose \
    -O "${out_path}" \
    "${url}"
}

FLOW_FILES=(
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/config.json"
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/generation_config.json"
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/emu3.tiktoken"
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/emu3_vision_tokens.txt"
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/special_tokens_map.json"
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/tokenizer_config.json"
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/model.safetensors.index.json"
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/model-00001-of-00004.safetensors"
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/model-00002-of-00004.safetensors"
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/model-00003-of-00004.safetensors"
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/model-00004-of-00004.safetensors"
  "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/training_args.bin"
)

NUPLAN_FILES=(
  "Emu3_NuPlan_Pretrain_Cktps/config.json"
  "Emu3_NuPlan_Pretrain_Cktps/generation_config.json"
  "Emu3_NuPlan_Pretrain_Cktps/emu3.tiktoken"
  "Emu3_NuPlan_Pretrain_Cktps/emu3_vision_tokens.txt"
  "Emu3_NuPlan_Pretrain_Cktps/special_tokens_map.json"
  "Emu3_NuPlan_Pretrain_Cktps/tokenizer_config.json"
  "Emu3_NuPlan_Pretrain_Cktps/model.safetensors.index.json"
  "Emu3_NuPlan_Pretrain_Cktps/model-00001-of-00004.safetensors"
  "Emu3_NuPlan_Pretrain_Cktps/model-00002-of-00004.safetensors"
  "Emu3_NuPlan_Pretrain_Cktps/model-00003-of-00004.safetensors"
  "Emu3_NuPlan_Pretrain_Cktps/model-00004-of-00004.safetensors"
  "Emu3_NuPlan_Pretrain_Cktps/training_args.bin"
)

DATA_FILES=(
  "navsim_emu_vla_256_144_test_pre_1s.pkl"
  "navsim_emu_vla_256_144_trainval_pre_1s.pkl"
)

echo "HF_ENDPOINT=${HF_ENDPOINT}"
echo "REPO_ID=${REPO_ID}"

for f in "${FLOW_FILES[@]}"; do
  download_one "${f}" "${CKPT_DIR}"
done

for f in "${NUPLAN_FILES[@]}"; do
  download_one "${f}" "${CKPT_DIR}"
done

for f in "${DATA_FILES[@]}"; do
  download_one "${f}" "${DATA_DIR}"
done

echo "Download summary:"
du -sh "${CKPT_DIR}"/* "${DATA_DIR}"/* 2>/dev/null || true
find "${CKPT_DIR}" "${DATA_DIR}" -maxdepth 3 -type f | sed -n '1,160p'
