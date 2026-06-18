#!/usr/bin/env bash
set -euo pipefail

source /root/autodl-tmp/drivevla_repro/setup_env.sh
source /root/autodl-tmp/drivevla_repro/envs/drivevla/bin/activate

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

REPO_ROOT="/root/autodl-tmp/drivevla_repro/repo/DriveVLA-W0"
DRIVEVLA_REPRO_ROOT="/root/autodl-tmp/drivevla_repro"

WORLD_SIZE=1
RANK=0
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-23456}"
NGPUS=1

DATAPATH="${DATAPATH:-${DRIVEVLA_REPRO_ROOT}/data/navsim_emu_vla_256_144_trainval_existing_vq.pkl}"
ACTION_TOKENIZER_PATH="${ACTION_TOKENIZER_PATH:-${REPO_ROOT}/configs/fast}"
EXP_NAME="${EXP_NAME:-flow_matching_stage2_smoke}"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-${DRIVEVLA_REPRO_ROOT}/checkpoints/Emu3_NuPlan_Pretrain_Cktps}"
MODEL_CONFIG_PATH="${MODEL_CONFIG_PATH:-${REPO_ROOT}/configs/pi0_fast_video.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${DRIVEVLA_REPRO_ROOT}/checkpoints/flow_matching_stage2}"
LOGGING_DIR="${LOGGING_DIR:-${DRIVEVLA_REPRO_ROOT}/logs/${EXP_NAME}}"

MAX_STEPS="${MAX_STEPS:-5}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
ATTN_TYPE="${ATTN_TYPE:-sdpa}"
WARMUP_STEPS="${WARMUP_STEPS:-50}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
SAVE_FINAL_MODEL="${SAVE_FINAL_MODEL:-0}"
SAVE_STRATEGY="${SAVE_STRATEGY:-no}"
SAVE_STEPS="${SAVE_STEPS:-100}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-1}"
if [[ "${SAVE_FINAL_MODEL}" == "1" ]]; then
  export DRIVEVLA_SKIP_FINAL_SAVE=0
else
  export DRIVEVLA_SKIP_FINAL_SAVE="${DRIVEVLA_SKIP_FINAL_SAVE:-1}"
fi

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/utils:${REPO_ROOT}/reference/Emu3:${PYTHONPATH:-}"
export VLA_PATH_REPLACEMENTS="${VLA_PATH_REPLACEMENTS:-/mnt/vdb1/yingyan.li/repo/VLA/data/navsim/processed_data/:${DRIVEVLA_REPRO_ROOT}/data/navsim/processed_data/;/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/:${DRIVEVLA_REPRO_ROOT}/data/navsim/processed_data/}"

mkdir -p "${OUTPUT_DIR}" "${LOGGING_DIR}" "${DRIVEVLA_REPRO_ROOT}/logs"
cd "${REPO_ROOT}"

if [[ "${MODEL_CONFIG_PATH}" == "${MODEL_NAME_OR_PATH}" ]]; then
  echo "ERROR: MODEL_CONFIG_PATH must point to a Pi0 config, not MODEL_NAME_OR_PATH." >&2
  echo "Use ${REPO_ROOT}/configs/pi0_fast_video.json for Stage 2 Flow Matching." >&2
  exit 2
fi

python - "${MODEL_CONFIG_PATH}" <<'PY'
import json
import os
import sys

path = sys.argv[1]
if os.path.isdir(path):
    path = os.path.join(path, "config.json")
with open(path, "r") as f:
    cfg = json.load(f)

action_cfg = cfg.get("action_config") or {}
expected = {
    "model_type": "Emu3Pi0",
    "action_dim": 3,
    "action_frames": 8,
}
expected_action = {
    "hidden_size": 1024,
    "intermediate_size": 512,
    "max_position_embeddings": 2400,
    "pre_action_frames": 3,
}

errors = []
for key, value in expected.items():
    if cfg.get(key) != value:
        errors.append(f"{key}={cfg.get(key)!r}, expected {value!r}")
for key, value in expected_action.items():
    if action_cfg.get(key) != value:
        errors.append(f"action_config.{key}={action_cfg.get(key)!r}, expected {value!r}")

if errors:
    raise SystemExit("Invalid Stage 2 Pi0 config: " + "; ".join(errors))

print(f"Using Stage 2 Pi0 config: {path}")
PY

python -m torch.distributed.run \
  --nproc_per_node=${NGPUS} \
  --nnodes=1 \
  --node_rank=${RANK} \
  --master_addr=${MASTER_ADDR} \
  --master_port=${MASTER_PORT} \
  utils/train_pi0.py \
  --model_name_or_path "${MODEL_NAME_OR_PATH}" \
  --model_config_path "${MODEL_CONFIG_PATH}" \
  --actions_format fast \
  --action_tokenizer_path "${ACTION_TOKENIZER_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --logging_dir "${LOGGING_DIR}" \
  --learning_rate 5e-5 \
  --null_prompt_prob 0.15 \
  --weight_decay 0.1 \
  --min_learning_rate 1e-6 \
  --max_grad_norm 5.0 \
  --adam_beta1 0.9 \
  --adam_beta2 0.95 \
  --adam_epsilon 1e-6 \
  --bf16 True \
  --tf32 True \
  --data_path "${DATAPATH}" \
  --freeze_vlm False \
  --max_steps "${MAX_STEPS}" \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}" \
  --attn_type "${ATTN_TYPE}" \
  --lr_scheduler_type cosine_with_min_lr \
  --warmup_steps "${WARMUP_STEPS}" \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
  --frames 1 \
  --action_frames 8 \
  --max_position_embeddings 1400 \
  --seed 0 \
  --logging_steps "${LOGGING_STEPS}" \
  --gradient_checkpointing True \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --save_strategy "${SAVE_STRATEGY}" \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT}" \
  --eval_strategy no \
  --apply_loss_on_only_vision True \
  --apply_loss_on_only_action False \
  --actions True \
  --use_gripper False \
  --driving True \
  --evaluation_strategy no \
  --per_device_eval_batch_size 1 \
  --eval_accumulation_steps 1 \
  --use_previous_actions True \
  --action_dim 3 \
  --train_action_only False \
  --action_loss_weight 1.0 \
  --action_sample_steps 10 \
  --report_to tensorboard
