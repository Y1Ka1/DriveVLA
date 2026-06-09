#!/usr/bin/env bash
set -euo pipefail

source /root/autodl-tmp/drivevla_repro/setup_env.sh

RAW_DIR="${DRIVEVLA_ROOT}/data/navsim/raw"
DONE_DIR="${RAW_DIR}/.done"

DOWNLOAD_TRAINVAL="${DOWNLOAD_TRAINVAL:-1}"
DOWNLOAD_TEST="${DOWNLOAD_TEST:-1}"
DOWNLOAD_CAMERA="${DOWNLOAD_CAMERA:-1}"
DOWNLOAD_LIDAR="${DOWNLOAD_LIDAR:-0}"
DOWNLOAD_MAPS="${DOWNLOAD_MAPS:-1}"
HF_DATASET_ENDPOINT="${HF_DATASET_ENDPOINT:-https://hf-mirror.com}"
WGET_EXTRA_OPTS="${WGET_EXTRA_OPTS:---progress=dot:giga}"

TRAINVAL_START_IDX="${TRAINVAL_START_IDX:-0}"
TRAINVAL_END_IDX="${TRAINVAL_END_IDX:-199}"
TEST_START_IDX="${TEST_START_IDX:-0}"
TEST_END_IDX="${TEST_END_IDX:-31}"

mkdir -p "${RAW_DIR}" "${DONE_DIR}"
cd "${RAW_DIR}"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

wget_resume() {
  local url="$1"
  local out="${2:-}"
  if [[ -n "${out}" ]]; then
    wget -c ${WGET_EXTRA_OPTS} --tries=0 --timeout=120 --read-timeout=120 --waitretry=10 --retry-connrefused -O "${out}" "${url}"
  else
    wget -c ${WGET_EXTRA_OPTS} --tries=0 --timeout=120 --read-timeout=120 --waitretry=10 --retry-connrefused "${url}"
  fi
}

extract_with_marker() {
  local file="$1"
  local marker="$2"

  if [[ -f "${marker}" ]]; then
    log "[skip] ${file}"
    return 0
  fi

  log "[extract] ${file}"
  tar -xzf "${file}"
  rm -f "${file}"
  touch "${marker}"
  log "[done] ${file}"
}

download_maps() {
  local marker="${DONE_DIR}/maps.done"
  if [[ -f "${marker}" ]]; then
    log "[skip] maps"
    return 0
  fi

  wget_resume "https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip"
  unzip -n nuplan-maps-v1.1.zip
  rm -f nuplan-maps-v1.1.zip
  if [[ -d nuplan-maps-v1.0 && ! -e maps ]]; then
    mv nuplan-maps-v1.0 maps
  fi
  touch "${marker}"
  log "[done] maps"
}

download_split() {
  local split="$1"
  local start_idx="$2"
  local end_idx="$3"

  local meta_file="openscene_metadata_${split}.tgz"
  local meta_marker="${DONE_DIR}/${split}_metadata.done"
  if [[ ! -f "${meta_marker}" ]]; then
    wget_resume "${HF_DATASET_ENDPOINT}/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/${meta_file}"
  fi
  extract_with_marker "${meta_file}" "${meta_marker}"

  if [[ "${DOWNLOAD_CAMERA}" == "1" ]]; then
    for idx in $(seq "${start_idx}" "${end_idx}"); do
      local file="openscene_sensor_${split}_camera_${idx}.tgz"
      local marker="${DONE_DIR}/${split}_camera_${idx}.done"
      if [[ -f "${marker}" ]]; then
        log "[skip] ${file}"
        continue
      fi
      wget_resume "${HF_DATASET_ENDPOINT}/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_${split}_camera/${file}"
      extract_with_marker "${file}" "${marker}"
    done
  fi

  if [[ "${DOWNLOAD_LIDAR}" == "1" ]]; then
    for idx in $(seq "${start_idx}" "${end_idx}"); do
      local file="openscene_sensor_${split}_lidar_${idx}.tgz"
      local marker="${DONE_DIR}/${split}_lidar_${idx}.done"
      if [[ -f "${marker}" ]]; then
        log "[skip] ${file}"
        continue
      fi
      wget_resume "${HF_DATASET_ENDPOINT}/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_${split}_lidar/${file}"
      extract_with_marker "${file}" "${marker}"
    done
  fi
}

if [[ "${DOWNLOAD_MAPS}" == "1" ]]; then
  download_maps
fi

if [[ "${DOWNLOAD_TRAINVAL}" == "1" ]]; then
  download_split "trainval" "${TRAINVAL_START_IDX}" "${TRAINVAL_END_IDX}"
fi

if [[ "${DOWNLOAD_TEST}" == "1" ]]; then
  download_split "test" "${TEST_START_IDX}" "${TEST_END_IDX}"
fi

log "[summary]"
du -sh "${DRIVEVLA_ROOT}/data/navsim"/* 2>/dev/null || true
find "${DRIVEVLA_ROOT}/data/navsim" -maxdepth 3 -type d | sort | sed -n '1,120p'
