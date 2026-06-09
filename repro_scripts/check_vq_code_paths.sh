#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/drivevla_repro
PROCESSED=${ROOT}/data/navsim/processed_data
OUTDIR=${ROOT}/logs/vq_path_check
mkdir -p "${OUTDIR}"

check_one() {
  local name="$1"
  local pkl="$2"
  local all_paths="${OUTDIR}/${name}_all_local_paths.txt"
  local exists_paths="${OUTDIR}/${name}_exists.txt"
  local missing_paths="${OUTDIR}/${name}_missing.txt"

  echo "[extract] ${pkl}"
  strings -n 20 "${pkl}" \
    | rg '\.npy$' \
    | sed "s#/mnt/vdb1/yingyan.li/repo/VLA/data/navsim/processed_data/#${PROCESSED}/#g" \
    | sed "s#/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/#${PROCESSED}/#g" \
    | sort -u > "${all_paths}"

  : > "${exists_paths}"
  : > "${missing_paths}"
  while IFS= read -r path; do
    if [[ -f "${path}" ]]; then
      printf '%s\n' "${path}" >> "${exists_paths}"
    else
      printf '%s\n' "${path}" >> "${missing_paths}"
    fi
  done < "${all_paths}"

  local total exists missing
  total=$(wc -l < "${all_paths}")
  exists=$(wc -l < "${exists_paths}")
  missing=$(wc -l < "${missing_paths}")
  echo "${name}: total=${total} exists=${exists} missing=${missing}"
}

check_one test "${ROOT}/data/navsim_emu_vla_256_144_test_pre_1s.pkl"
check_one trainval "${ROOT}/data/navsim_emu_vla_256_144_trainval_pre_1s.pkl"
