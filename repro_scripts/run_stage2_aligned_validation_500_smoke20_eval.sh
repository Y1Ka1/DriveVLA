#!/usr/bin/env bash
set -euo pipefail

source /root/autodl-tmp/drivevla_repro/setup_env.sh
source /root/autodl-tmp/drivevla_repro/envs/drivevla/bin/activate

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ "${OMP_NUM_THREADS:-}" == "0" || -z "${OMP_NUM_THREADS:-}" ]]; then
  export OMP_NUM_THREADS=8
fi
if [[ "${MKL_NUM_THREADS:-}" == "0" || -z "${MKL_NUM_THREADS:-}" ]]; then
  export MKL_NUM_THREADS=8
fi

REPRO_ROOT="/root/autodl-tmp/drivevla_repro"
REPO_ROOT="${REPRO_ROOT}/repo/DriveVLA-W0"

export DRIVEVLA_ROOT="${REPO_ROOT}"
export VLA_ACTION_TOKENIZER="${VLA_ACTION_TOKENIZER:-${REPO_ROOT}/configs/fast}"
export VLA_VLM_MODEL="${VLA_VLM_MODEL:-${REPRO_ROOT}/checkpoints/Emu3_NuPlan_Pretrain_Cktps}"
export VLA_NORM_STATS="${VLA_NORM_STATS:-${REPO_ROOT}/configs/normalizer_navsim_trainval/norm_stats.json}"
export VLA_TOKEN_YAML="${VLA_TOKEN_YAML:-${REPO_ROOT}/inference/navsim/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navtest_smoke20.yaml}"
export VLA_PATH_REPLACEMENTS="${VLA_PATH_REPLACEMENTS:-/mnt/vdb1/yingyan.li/repo/VLA/data/navsim/processed_data/:${REPRO_ROOT}/data/navsim/processed_data/;/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/:${REPRO_ROOT}/data/navsim/processed_data/}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/inference/vla:${REPO_ROOT}/inference/navsim/navsim:${REPO_ROOT}/utils:${PYTHONPATH:-}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-${REPRO_ROOT}/data/navsim/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${REPRO_ROOT}/data/navsim}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-${REPRO_ROOT}/data/navsim/maps}"

export EMU_HUB="${EMU_HUB:-${REPRO_ROOT}/checkpoints/flow_matching_stage2_aligned_validation_500_bs32_accum3}"
export OUTPUT_DIR="${OUTPUT_DIR:-${REPRO_ROOT}/logs/flow_matching_stage2_aligned_validation_500_bs32_accum3_smoke20/json_output}"
export TEST_DATA_PKL="${TEST_DATA_PKL:-${REPRO_ROOT}/data/navsim_emu_vla_256_144_test_pre_1s_smoke20.pkl}"
export VLA_NUM_WORKERS="${VLA_NUM_WORKERS:-2}"
export VLA_NUM_INFERENCE_STEPS="${VLA_NUM_INFERENCE_STEPS:-10}"

mkdir -p "${OUTPUT_DIR}" "${REPRO_ROOT}/logs" "${NAVSIM_EXP_ROOT}"
cd "${REPO_ROOT}"

python -m torch.distributed.run --nproc_per_node=1 inference/vla/inference_action_navsim_flow_matching_vava.py \
  --emu_hub "${EMU_HUB}" \
  --output_dir "${OUTPUT_DIR}" \
  --test_data_pkl "${TEST_DATA_PKL}" \
  --token_yaml "${VLA_TOKEN_YAML}" \
  --num_workers "${VLA_NUM_WORKERS}" \
  --num_inference_steps "${VLA_NUM_INFERENCE_STEPS}" \
  --skip_existing

PYTHON_ENV="${PYTHON_ENV:-${REPRO_ROOT}/envs/navsim_eval/bin/python}"
EXPERIMENT_PATH="${OUTPUT_DIR}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-flow_matching_stage2_aligned_validation_500_smoke20}"
METRIC_CACHE_PATH="${METRIC_CACHE_PATH:-${REPRO_ROOT}/data/navsim/metric_cache_navtest_full}"
ANCHOR_BASED="${ANCHOR_BASED:-false}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtest_smoke20}"
WORKER="${WORKER:-sequential}"

export PYTHON_ENV EXPERIMENT_PATH EXPERIMENT_NAME METRIC_CACHE_PATH ANCHOR_BASED TRAIN_TEST_SPLIT WORKER
"${PYTHON_ENV}" inference/navsim/navsim/navsim/planning/script/run_pdm_score.py \
  train_test_split="${TRAIN_TEST_SPLIT}" \
  worker="${WORKER}" \
  agent=emu_vla_agent \
  agent.experiment_path="${EXPERIMENT_PATH}" \
  agent.anchor_based="${ANCHOR_BASED}" \
  experiment_name="${EXPERIMENT_NAME}" \
  metric_cache_path="${METRIC_CACHE_PATH}"
