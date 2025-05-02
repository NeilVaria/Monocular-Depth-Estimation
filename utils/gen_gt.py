#!/usr/bin/env python3
"""
generate_pseudo_velo_gt_list.py

Project Velodyne LiDAR for only the missing split entries and write
them as 16-bit PNGs (depth×256) into your merged GT folder.

Usage:
  python generate_pseudo_velo_gt_list.py \
    --raw_root     /path/to/KITTI_raw_root \
    --gt_root      /path/to/all_groundtruth \
    --missing_list missing_entries.txt
"""

import os
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np
from PIL import Image

# Monodepth2 utility for LiDAR→image projection
from monodepth.kitti_utils import generate_depth_map

def main():
    parser = argparse.ArgumentParser(
        description="Generate Velodyne-based pseudo-GT for missing entries"
    )
    parser.add_argument('--raw_root',     required=True,
                        help="KITTI raw root (folders like 2011_*/)")
    parser.add_argument('--gt_root',      required=True,
                        help="Merged GT root (all_groundtruth)")
    parser.add_argument('--missing_list', required=True,
                        help="List of missing entries (folder frame side)")
    args = parser.parse_args()

    raw_root    = Path(args.raw_root)
    gt_root     = Path(args.gt_root)
    missing_txt = Path(args.missing_list)

    # Read lines: each "folder frame side"
    lines = []
    with open(missing_txt) as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            folder, frame_id, side = ln.split()
            lines.append((folder, int(frame_id), side))

    print(f"Generating Velodyne GT for {len(lines)} missing entries…")
    for folder, frame_id, side in tqdm(lines, desc="Projecting LiDAR"):
        # Determine cam index and folder names
        cam_idx = 2 if side == 'l' else 3
        cam_str = 'image_02' if side == 'l' else 'image_03'

        # Paths
        # calib_dir must contain calib_cam_to_cam.txt & calib_velo_to_cam.txt
        date = folder.split('/')[0]  
        calib_dir = raw_root / date
        velo_file = raw_root / folder / 'velodyne_points' / 'data' / f"{frame_id:010d}.bin"

        # Skip if data missing
        if not calib_dir.is_dir() or not velo_file.is_file():
            tqdm.write(f"⚠ Skipping missing data for {folder} {frame_id} {side}")
            continue

        # Project
        depth = generate_depth_map(
            str(calib_dir),
            str(velo_file),
            cam_idx,
            vel_depth=True
        )  # float32 meters, shape (H,W)

        # Encode to PNG: depth × 256 → uint16
        depth_png = (depth * 256.0).astype(np.uint16)

        # Save into gt_root/cam_str/<drive>/<frame>.png
        drive = Path(folder).name
        out_dir = gt_root / cam_str / drive
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{frame_id:010d}.png"
        Image.fromarray(depth_png).save(out_path)

    print("✔ Done – pseudo-GT written into:", gt_root)

if __name__ == "__main__":
    main()
