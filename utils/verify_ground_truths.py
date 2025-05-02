#!/usr/bin/env python3
import os
from pathlib import Path
from tqdm import tqdm
import argparse

def main():
    parser = argparse.ArgumentParser(description="Verify GT & list missing split entries")
    parser.add_argument('--split_dir', required=False,
                        default="monodepth/splits/eigen_zhou")
    parser.add_argument('--gt_root',   required=True,
                        help="root of merged ground truth directory")
    parser.add_argument('--out_list',  default="missing_entries.txt",
                        help="where to write missing entries (folder frame side)")
    args = parser.parse_args()

    split_dir = Path(args.split_dir)
    gt_root   = Path(args.gt_root)

    # Read train+val split lines
    entries = []
    for fn in ("train_files.txt","val_files.txt"):
        p = split_dir / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing split file: {p}")
        with open(p) as fh:
            for line in fh:
                folder, frame_id, side = line.strip().split()
                entries.append((folder, frame_id, side))

    total = len(entries)
    found = []
    missing = []

    for folder, frame_id, side in tqdm(entries, desc="Checking GT"):
        cam = "image_02" if side=="l" else "image_03"
        drive = Path(folder).name
        fname = f"{int(frame_id):010d}.png"
        expected = gt_root / cam / drive / fname
        if expected.is_file():
            found.append(expected)
        else:
            missing.append((folder, frame_id, side))

    print(f"\nTotal entries: {total}")
    print(f"  ✔ Found:    {len(found)}")
    print(f"  ❌ Missing:  {len(missing)}")

    if missing:
        print(f"Writing {len(missing)} missing entries to {args.out_list}")
        with open(args.out_list, 'w') as out:
            for folder, frame_id, side in missing:
                out.write(f"{folder} {frame_id} {side}\n")
    else:
        print("✅ All GT files present.")

if __name__=="__main__":
    main()