#!/usr/bin/env bash
set -euo pipefail

source /root/autodl-tmp/drivevla_repro/setup_env.sh
source /root/autodl-tmp/drivevla_repro/envs/drivevla/bin/activate

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

REPO_ROOT="/root/autodl-tmp/drivevla_repro/repo/DriveVLA-W0"
DRIVEVLA_REPRO_ROOT="/root/autodl-tmp/drivevla_repro"

export DRIVEVLA_ROOT="${REPO_ROOT}"
export VLA_ACTION_TOKENIZER="${VLA_ACTION_TOKENIZER:-${REPO_ROOT}/configs/fast}"
export VLA_VLM_MODEL="${VLA_VLM_MODEL:-${DRIVEVLA_REPRO_ROOT}/checkpoints/Emu3_NuPlan_Pretrain_Cktps}"
export VLA_NORM_STATS="${VLA_NORM_STATS:-${REPO_ROOT}/configs/normalizer_navsim_trainval/norm_stats.json}"
export VLA_TOKEN_YAML="${VLA_TOKEN_YAML:-${REPO_ROOT}/inference/navsim/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml}"
export VLA_PATH_REPLACEMENTS="${VLA_PATH_REPLACEMENTS:-/mnt/vdb1/yingyan.li/repo/VLA/data/navsim/processed_data/:${DRIVEVLA_REPRO_ROOT}/data/navsim/processed_data/;/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/:${DRIVEVLA_REPRO_ROOT}/data/navsim/processed_data/}"

export EMU_HUB="${EMU_HUB:-${DRIVEVLA_REPRO_ROOT}/checkpoints/Emu3_Flow_Matching_Action_Expert_PDMS_87.2}"
export OUTPUT_DIR="${OUTPUT_DIR:-${DRIVEVLA_REPRO_ROOT}/logs/flow_matching_pdms_87_2_json_output}"
export TEST_DATA_PKL="${TEST_DATA_PKL:-${DRIVEVLA_REPRO_ROOT}/data/navsim_emu_vla_256_144_test_pre_1s.pkl}"

export VLA_NUM_WORKERS="${VLA_NUM_WORKERS:-2}"
export VLA_BATCH_SIZE="${VLA_BATCH_SIZE:-1}"
export PYTHONPATH="${REPO_ROOT}/inference/vla:${REPO_ROOT}/inference/navsim/navsim:${REPO_ROOT}:${REPO_ROOT}/utils:${PYTHONPATH:-}"

mkdir -p "${OUTPUT_DIR}" "${DRIVEVLA_REPRO_ROOT}/logs"
cd "${REPO_ROOT}"

EXTRA_ARGS=()
if [[ "${VLA_SKIP_EXISTING:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--skip_existing)
fi

python -m torch.distributed.run --nproc_per_node=1 inference/vla/inference_action_navsim_flow_matching_vava.py \
  --emu_hub "${EMU_HUB}" \
  --output_dir "${OUTPUT_DIR}" \
  --test_data_pkl "${TEST_DATA_PKL}" \
  --token_yaml "${VLA_TOKEN_YAML}" \
  --num_workers "${VLA_NUM_WORKERS}" \
  --num_inference_steps "${VLA_NUM_INFERENCE_STEPS:-10}" \
  "${EXTRA_ARGS[@]}"
