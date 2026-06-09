import argparse
import os
import os.path as osp
import re
import sys
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel


def natural_sort_key(path):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", path)]


def load_images(folder_path, size, interval):
    image_paths = sorted(os.listdir(folder_path), key=natural_sort_key)[::interval]
    images = [Image.open(osp.join(folder_path, img)).convert("RGB").resize(size) for img in image_paths]
    return images, image_paths


def image_level_enc_dec(images, model, processor, save_codes_path, batch_size=1, image_paths=None):
    os.makedirs(save_codes_path, exist_ok=True)
    with torch.no_grad():
        for start_idx in range(0, len(images), batch_size):
            batch_images = images[start_idx : start_idx + batch_size]
            batch = processor(batch_images, return_tensors="pt")["pixel_values"].cuda()
            t1 = time.time()
            codes = model.encode(batch)
            print(f"encoded batch {start_idx}:{start_idx + len(batch_images)} in {(time.time() - t1) * 1000:.1f} ms")
            for idx, code in enumerate(codes):
                img_name = image_paths[start_idx + idx].replace(".jpg", "").replace(".png", "").replace(".jpeg", "")
                np.save(osp.join(save_codes_path, f"{img_name}.npy"), code.detach().cpu().numpy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-hub", required=True)
    parser.add_argument("--video-root", required=True)
    parser.add_argument("--video-codes-save", required=True)
    parser.add_argument("--video-recon-save", required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--size", type=int, nargs=2, default=[256, 144])
    parser.add_argument("--interval", type=int, default=1)
    parser.add_argument("--min-pixels", type=int, default=256 * 144)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Emu3 VQ extraction. Run this after switching to GPU mode.")

    os.makedirs(args.video_codes_save, exist_ok=True)
    os.makedirs(args.video_recon_save, exist_ok=True)

    model = AutoModel.from_pretrained(args.model_hub, trust_remote_code=True).eval().cuda()
    processor = AutoImageProcessor.from_pretrained(args.model_hub, trust_remote_code=True)
    processor.min_pixels = args.min_pixels

    videos = sorted(os.listdir(args.video_root))[args.rank :: args.world_size]
    for video in tqdm(videos, desc="Processing NAVSIM videos"):
        cam_dir = osp.join(args.video_root, video, "CAM_F0")
        if not osp.isdir(cam_dir):
            print(f"[skip] missing CAM_F0: {cam_dir}")
            continue

        processed_codes_path = osp.join(args.video_codes_save, video)
        if osp.exists(processed_codes_path):
            print(f"[skip] existing: {processed_codes_path}")
            continue

        images, image_paths = load_images(cam_dir, tuple(args.size), args.interval)
        image_level_enc_dec(images, model, processor, processed_codes_path, image_paths=image_paths)


if __name__ == "__main__":
    sys.exit(main())

