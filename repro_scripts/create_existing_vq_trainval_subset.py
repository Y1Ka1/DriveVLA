#!/usr/bin/env python3
import os
import pickle
from pathlib import Path


ROOT = Path("/root/autodl-tmp/drivevla_repro")
INPUT = ROOT / "data/navsim_emu_vla_256_144_trainval_pre_1s.pkl"
OUTPUT = ROOT / "data/navsim_emu_vla_256_144_trainval_existing_vq.pkl"

REPLACEMENTS = [
    (
        "/mnt/vdb1/yingyan.li/repo/VLA/data/navsim/processed_data/",
        str(ROOT / "data/navsim/processed_data") + "/",
    ),
    (
        "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/",
        str(ROOT / "data/navsim/processed_data") + "/",
    ),
]


def localize(path: str) -> str:
    for old, new in REPLACEMENTS:
        path = path.replace(old, new)
    return path


def paths_exist(scene: dict) -> bool:
    for key in ("image", "pre_1s_image"):
        for path in scene.get(key, []):
            if not isinstance(path, str):
                return False
            if not os.path.exists(localize(path)):
                return False
    return True


def main() -> None:
    with INPUT.open("rb") as f:
        data = pickle.load(f)

    kept = []
    missing = 0
    for scene in data:
        if paths_exist(scene):
            kept.append(scene)
        else:
            missing += 1

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("wb") as f:
        pickle.dump(kept, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"input: {INPUT}")
    print(f"output: {OUTPUT}")
    print(f"total scenes: {len(data)}")
    print(f"kept scenes: {len(kept)}")
    print(f"dropped scenes: {missing}")
    print(f"kept ratio: {len(kept) / len(data):.4f}" if data else "kept ratio: n/a")


if __name__ == "__main__":
    main()
