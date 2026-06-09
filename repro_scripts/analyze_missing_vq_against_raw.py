#!/usr/bin/env python3
"""Build manifests for missing NAVSIM trainval VQ codes.

The official OpenScene/NAVSIM raw files are distributed as large camera shard
archives, not per image. This script identifies which missing VQ codes already
have their CAM_F0 raw jpg available locally and which logs still need raw data.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--missing-list", default="/root/autodl-tmp/drivevla_repro/logs/vq_path_check/trainval_missing.txt")
    p.add_argument("--raw-root", default="/root/autodl-tmp/drivevla_repro/data/navsim/raw/openscene-v1.1/sensor_blobs/trainval")
    p.add_argument("--out-dir", default="/root/autodl-tmp/drivevla_repro/logs/missing_vq_repair")
    return p.parse_args()


def npy_to_log_token(path: str) -> tuple[str, str]:
    p = Path(path.strip())
    if len(p.parts) < 2:
        raise ValueError(f"unexpected missing path: {path!r}")
    return p.parent.name, p.stem


def main() -> int:
    args = parse_args()
    missing_list = Path(args.missing_list)
    raw_root = Path(args.raw_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    seen = set()
    for line in missing_list.read_text().splitlines():
        if not line.strip():
            continue
        target = Path(line.strip())
        if target.is_file():
            continue
        log_name, token = npy_to_log_token(line)
        key = (log_name, token)
        if key in seen:
            continue
        seen.add(key)
        raw_jpg = raw_root / log_name / "CAM_F0" / f"{token}.jpg"
        rows.append(
            {
                "log_name": log_name,
                "token": token,
                "missing_vq_path": line.strip(),
                "raw_jpg_path": str(raw_jpg),
                "raw_exists": raw_jpg.is_file(),
            }
        )

    available = [r for r in rows if r["raw_exists"]]
    unavailable = [r for r in rows if not r["raw_exists"]]

    with (out_dir / "missing_vq_raw_status.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["log_name", "token", "raw_exists", "raw_jpg_path", "missing_vq_path"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)

    with (out_dir / "missing_vq_raw_available.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["log_name", "token", "raw_jpg_path", "missing_vq_path"],
            delimiter="\t",
        )
        writer.writeheader()
        for r in available:
            writer.writerow({k: r[k] for k in ["log_name", "token", "raw_jpg_path", "missing_vq_path"]})

    with (out_dir / "missing_vq_raw_unavailable.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["log_name", "token", "raw_jpg_path", "missing_vq_path"],
            delimiter="\t",
        )
        writer.writeheader()
        for r in unavailable:
            writer.writerow({k: r[k] for k in ["log_name", "token", "raw_jpg_path", "missing_vq_path"]})

    by_log_available = Counter(r["log_name"] for r in available)
    by_log_unavailable = Counter(r["log_name"] for r in unavailable)

    with (out_dir / "logs_with_available_missing_vq.tsv").open("w") as f:
        f.write("log_name\tmissing_vq_count\n")
        for log_name, count in by_log_available.most_common():
            f.write(f"{log_name}\t{count}\n")

    with (out_dir / "logs_still_need_raw.tsv").open("w") as f:
        f.write("log_name\tmissing_vq_count\n")
        for log_name, count in by_log_unavailable.most_common():
            f.write(f"{log_name}\t{count}\n")

    summary = {
        "missing_vq_total_unique": len(rows),
        "raw_available_now": len(available),
        "raw_unavailable_now": len(unavailable),
        "logs_with_available_missing_vq": len(by_log_available),
        "logs_still_need_raw": len(by_log_unavailable),
        "raw_root": str(raw_root),
        "out_dir": str(out_dir),
    }
    with (out_dir / "summary.txt").open("w") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    for k, v in summary.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
