"""Project each Eigen test frame into a separate array in gt_depths.npz."""

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from depth_kd.data import SPLITS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", type=Path, required=True)
    args = parser.parse_args()
    from monodepth.kitti_utils import generate_depth_map

    split_dir = SPLITS_DIR / "eigen"
    output = split_dir / "gt_depths.npz"
    if output.exists():
        raise FileExistsError(f"Move the existing archive before exporting again: {output}")

    entries = (split_dir / "test_files.txt").read_text().splitlines()
    depths = {}
    for line in tqdm(entries, desc="Projecting Eigen test frames"):
        if not line.strip():
            continue
        folder, frame, side = line.split()
        calibration = args.data_path / folder.split("/")[0]
        scan = args.data_path / folder / "velodyne_points" / "data" / f"{int(frame):010d}.bin"
        depth = generate_depth_map(
            str(calibration), str(scan), {"l": 2, "r": 3}[side], vel_depth=True
        )
        depths[f"depth_{len(depths):05d}"] = depth.astype(np.float32)
    np.savez_compressed(output, **depths)
    print(f"Saved {len(depths)} depth maps to {output}")


if __name__ == "__main__":
    main()
