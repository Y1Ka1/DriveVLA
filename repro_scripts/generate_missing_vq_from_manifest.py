#!/usr/bin/env python3
"""Generate only missing NAVSIM VQ codes listed in a manifest.

Run this after switching to GPU mode. It reads
logs/missing_vq_repair/missing_vq_raw_available.tsv and encodes only the raw
CAM_F0 jpg files whose target .npy VQ files are missing.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="/root/autodl-tmp/drivevla_repro/logs/missing_vq_repair/missing_vq_raw_available.tsv")
    p.add_argument("--model-hub", default="/root/autodl-tmp/drivevla_repro/checkpoints/Emu3-VisionTokenizer")
    p.add_argument("--size", type=int, nargs=2, default=[256, 144])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--min-pixels", type=int, default=256 * 144)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def load_manifest(path: Path, limit: int) -> list[dict[str, str]]:
    rows = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            target = Path(row["missing_vq_path"])
            raw = Path(row["raw_jpg_path"])
            if target.is_file() or not raw.is_file():
                continue
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    return rows


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Emu3 VQ extraction. Run after switching to GPU mode.")

    rows = load_manifest(Path(args.manifest), args.limit)
    print(f"pending rows: {len(rows)}")
    if not rows:
        return 0

    model = AutoModel.from_pretrained(args.model_hub, trust_remote_code=True).eval().cuda()
    processor = AutoImageProcessor.from_pretrained(args.model_hub, trust_remote_code=True)
    processor.min_pixels = args.min_pixels

    size = tuple(args.size)
    for start in tqdm(range(0, len(rows), args.batch_size), desc="Generating missing VQ"):
        batch_rows = rows[start : start + args.batch_size]
        images = [Image.open(r["raw_jpg_path"]).convert("RGB").resize(size) for r in batch_rows]
        pixel_values = processor(images, return_tensors="pt")["pixel_values"].cuda()
        with torch.no_grad():
            codes = model.encode(pixel_values)
        for row, code in zip(batch_rows, codes):
            out = Path(row["missing_vq_path"])
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, code.detach().cpu().numpy())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
