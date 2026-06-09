#!/usr/bin/env bash
set -euo pipefail

source /root/autodl-tmp/drivevla_repro/setup_env.sh

# Official NAVSIM/OpenScene v1.1 raw download helper, localized to the data disk.
# Defaults download metadata, maps, and camera blobs. Lidar is disabled by default
# because DriveVLA-W0's VQ extraction script uses front camera images.

RAW_DIR="${DRIVEVLA_ROOT}/data/navsim/raw"
DOWNLOAD_TRAINVAL="${DOWNLOAD_TRAINVAL:-1}"
DOWNLOAD_TEST="${DOWNLOAD_TEST:-1}"
DOWNLOAD_CAMERA="${DOWNLOAD_CAMERA:-1}"
DOWNLOAD_LIDAR="${DOWNLOAD_LIDAR:-0}"
DOWNLOAD_MAPS="${DOWNLOAD_MAPS:-1}"
HF_DATASET_ENDPOINT="${HF_DATASET_ENDPOINT:-https://hf-mirror.com}"

mkdir -p "${RAW_DIR}"
cd "${RAW_DIR}"

wget_resume() {
  local url="$1"
  local out="${2:-}"
  if [[ -n "${out}" ]]; then
    wget -c --tries=0 --timeout=120 --read-timeout=120 --waitretry=10 --retry-connrefused -O "${out}" "${url}"
  else
    wget -c --tries=0 --timeout=120 --read-timeout=120 --waitretry=10 --retry-connrefused "${url}"
  fi
}

extract_tgz() {
  local file="$1"
  echo "[extract] ${file}"
  tar -xzf "${file}"
  rm -f "${file}"
}

download_maps() {
  wget_resume "https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip"
  unzip -n nuplan-maps-v1.1.zip
  rm -f nuplan-maps-v1.1.zip
  if [[ -d nuplan-maps-v1.0 && ! -e maps ]]; then
    mv nuplan-maps-v1.0 maps
  fi
}

download_split() {
  local split="$1"
  local last_idx="$2"

  wget_resume "${HF_DATASET_ENDPOINT}/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_${split}.tgz"
  extract_tgz "openscene_metadata_${split}.tgz"

  if [[ "${DOWNLOAD_CAMERA}" == "1" ]]; then
    for idx in $(seq 0 "${last_idx}"); do
      local file="openscene_sensor_${split}_camera_${idx}.tgz"
      wget_resume "${HF_DATASET_ENDPOINT}/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_${split}_camera/${file}"
      extract_tgz "${file}"
    done
  fi

  if [[ "${DOWNLOAD_LIDAR}" == "1" ]]; then
    for idx in $(seq 0 "${last_idx}"); do
      local file="openscene_sensor_${split}_lidar_${idx}.tgz"
      wget_resume "${HF_DATASET_ENDPOINT}/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_${split}_lidar/${file}"
      extract_tgz "${file}"
    done
  fi

  mkdir -p "${DRIVEVLA_ROOT}/data/navsim/navsim_logs" "${DRIVEVLA_ROOT}/data/navsim/sensor_blobs"
  if [[ -d openscene-v1.1/meta_datas ]]; then
    rm -rf "${DRIVEVLA_ROOT}/data/navsim/navsim_logs/${split}"
    mv openscene-v1.1/meta_datas "${DRIVEVLA_ROOT}/data/navsim/navsim_logs/${split}"
  fi
  if [[ -d openscene-v1.1/sensor_blobs ]]; then
    rm -rf "${DRIVEVLA_ROOT}/data/navsim/sensor_blobs/${split}"
    mv openscene-v1.1/sensor_blobs "${DRIVEVLA_ROOT}/data/navsim/sensor_blobs/${split}"
  fi
  rm -rf openscene-v1.1
}

if [[ "${DOWNLOAD_MAPS}" == "1" ]]; then
  download_maps
fi

if [[ "${DOWNLOAD_TRAINVAL}" == "1" ]]; then
  download_split "trainval" 199
fi

if [[ "${DOWNLOAD_TEST}" == "1" ]]; then
  download_split "test" 31
fi

echo "[summary]"
du -sh "${DRIVEVLA_ROOT}/data/navsim"/* 2>/dev/null || true
find "${DRIVEVLA_ROOT}/data/navsim" -maxdepth 3 -type d | sort | sed -n '1,120p'
