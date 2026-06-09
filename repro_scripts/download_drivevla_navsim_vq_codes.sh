#!/usr/bin/env bash
set -euo pipefail

source /root/autodl-tmp/drivevla_repro/setup_env.sh

REPO_ID="${REPO_ID:-huyhung411991/DriveVLA-W0}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
PROCESSED_DIR="${DRIVEVLA_ROOT}/data/navsim/processed_data"
ARCHIVE_DIR="${PROCESSED_DIR}/_archives"

mkdir -p "${PROCESSED_DIR}" "${ARCHIVE_DIR}"

download_first() {
  local output_name="$1"
  shift

  local dst="${ARCHIVE_DIR}/${output_name}"
  if [[ -s "${dst}" ]]; then
    echo "[skip] existing archive: ${dst}"
    return 0
  fi

  for remote_path in "$@"; do
    local url="${HF_ENDPOINT}/${REPO_ID}/resolve/main/${remote_path}"
    echo "[probe] ${url}"
    if wget --spider --server-response --max-redirect=5 --timeout=30 "${url}" >/tmp/drivevla_vq_probe.log 2>&1; then
      echo "[download] ${remote_path}"
      wget -c --tries=0 --timeout=120 --read-timeout=120 --waitretry=10 --retry-connrefused \
        -O "${dst}" "${url}"
      return 0
    fi
  done

  echo "[missing] could not find any candidate for ${output_name}" >&2
  return 1
}

download_first "train_vq_codes.zip" \
  "train_vp_codes.zip" \
  "train_vq_codes.zip" \
  "trainval_vq_codes.zip" \
  "trainval_vq_codes_256_144.zip" \
  "data/navsim/processed_data/train_vq_codes.zip" \
  "data/navsim/processed_data/train_vp_codes.zip" \
  "data/navsim/processed_data/trainval_vq_codes.zip" \
  "data/navsim/processed_data/trainval_vq_codes_256_144.zip"

download_first "test_vq_codes.zip" \
  "test_vq_codes.zip" \
  "test_vq_codes_256_144.zip" \
  "data/navsim/processed_data/test_vq_codes.zip" \
  "data/navsim/processed_data/test_vq_codes_256_144.zip"

echo "[extract] archives into ${PROCESSED_DIR}"
unzip -n "${ARCHIVE_DIR}/train_vq_codes.zip" -d "${PROCESSED_DIR}"
unzip -n "${ARCHIVE_DIR}/test_vq_codes.zip" -d "${PROCESSED_DIR}"

NESTED_PROCESSED_DIR="${PROCESSED_DIR}/data/navsim/processed_data"
if [[ -d "${NESTED_PROCESSED_DIR}/trainval_vq_codes_256_144" && ! -e "${PROCESSED_DIR}/trainval_vq_codes_256_144" ]]; then
  mv "${NESTED_PROCESSED_DIR}/trainval_vq_codes_256_144" "${PROCESSED_DIR}/trainval_vq_codes_256_144"
fi
if [[ -d "${NESTED_PROCESSED_DIR}/test_vq_codes_256_144" && ! -e "${PROCESSED_DIR}/test_vq_codes_256_144" ]]; then
  mv "${NESTED_PROCESSED_DIR}/test_vq_codes_256_144" "${PROCESSED_DIR}/test_vq_codes_256_144"
fi

# The released pickle references trainval_vq_codes_256_144 and test_vq_codes_256_144.
# Normalize common archive directory names to those expected names without overwriting data.
if [[ ! -e "${PROCESSED_DIR}/trainval_vq_codes_256_144" ]]; then
  if [[ -d "${PROCESSED_DIR}/train_vq_codes_256_144" ]]; then
    mv "${PROCESSED_DIR}/train_vq_codes_256_144" "${PROCESSED_DIR}/trainval_vq_codes_256_144"
  elif [[ -d "${PROCESSED_DIR}/train_vq_codes" ]]; then
    mv "${PROCESSED_DIR}/train_vq_codes" "${PROCESSED_DIR}/trainval_vq_codes_256_144"
  elif [[ -d "${PROCESSED_DIR}/trainval_vq_codes" ]]; then
    mv "${PROCESSED_DIR}/trainval_vq_codes" "${PROCESSED_DIR}/trainval_vq_codes_256_144"
  fi
fi

if [[ ! -e "${PROCESSED_DIR}/test_vq_codes_256_144" ]]; then
  if [[ -d "${PROCESSED_DIR}/test_vq_codes" ]]; then
    mv "${PROCESSED_DIR}/test_vq_codes" "${PROCESSED_DIR}/test_vq_codes_256_144"
  fi
fi

echo "[summary]"
du -sh "${PROCESSED_DIR}"/* 2>/dev/null || true
find "${PROCESSED_DIR}" -maxdepth 2 -type d | sort | sed -n '1,80p'
