#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${START_IDX:-}" || -z "${END_IDX:-}" ]]; then
  echo "Usage: START_IDX=108 END_IDX=108 bash $0" >&2
  exit 2
fi

setsid env \
  DOWNLOAD_MAPS=0 \
  DOWNLOAD_TEST=0 \
  DOWNLOAD_TRAINVAL=1 \
  TRAINVAL_START_IDX="${START_IDX}" \
  TRAINVAL_END_IDX="${END_IDX}" \
  HTTP_PROXY= HTTPS_PROXY= ALL_PROXY= \
  http_proxy= https_proxy= all_proxy= \
  WGET_EXTRA_OPTS="${WGET_EXTRA_OPTS:---progress=dot:giga}" \
  bash /root/autodl-tmp/drivevla_repro/scripts/download_navsim_v11_official_raw_resume_safe.sh \
  >> /root/autodl-tmp/drivevla_repro/logs/navsim_raw_targeted_download.log 2>&1 < /dev/null &

echo "$!"
