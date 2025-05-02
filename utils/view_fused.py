#!/usr/bin/env python3
"""
View a random fused depth sample alongside its ground truth and input image,
allowing separate directories for RGB images and ground-truth depths.
"""
import argparse
import os
import random
import h5py
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def readlines(path):
    with open(path, 'r') as f:
        return [l.strip() for l in f]

class KittiGTSample:
    """
    Loader for KITTI samples, with separate RGB and GT roots.
    Splits file lives under the repository at monodepth/splits/<split>/test_files.txt
    RGB images under img_root/<drive>/image_02/data/<frame>.jpg
    Ground truths under gt_root/image_02/<drive>_sync/<frame>.png
    """
    def __init__(self, splits_root, split, img_root, gt_root, show_image=False):
        self.img_root = img_root
        self.gt_root  = gt_root
        self.show_image = show_image
        # locate split file in splits_root
        split_dir = os.path.join(splits_root, 'splits', split)
        split_file = os.path.join(split_dir, 'train_files.txt')
        if not os.path.isfile(split_file):
            raise FileNotFoundError(f"Split file not found: {split_file}")
        self.lines = readlines(split_file)

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        folder, frame_str, side = self.lines[idx].split()
        frame = int(frame_str)
        cam_img = 'image_02' if side=='l' else 'image_03'

        # RGB
        if self.show_image:
            rgb_path = os.path.join(self.img_root, folder, cam_img, 'data', f"{frame:010d}.jpg")
            img = Image.open(rgb_path).convert('RGB')
            img_np = np.array(img) / 255.0
        else:
            img_np = None

        # GT depth
        drive_id = os.path.basename(folder)
        gt_path = os.path.join(self.gt_root, cam_img, drive_id, f"{frame:010d}.png")
        # gt_path = os.path.join(self.gt_root, 'image_02', f"{folder}_sync", f"{frame:010d}.png")
        gt_png = Image.open(gt_path)
        gt = np.array(gt_png).astype(np.float32) / 256.0
        mask = gt > 0

        return {'gt': gt, 'mask': mask, 'image': img_np}

if __name__ == '__main__':
    parser = argparse.ArgumentParser("View a random sample with separate RGB/GT roots")
    parser.add_argument('--splits_root', required=True,
                        help='Root path containing monodepth/splits/')
    parser.add_argument('--split',       required=True,
                        help='Split name, e.g. eigen_zhou')
    parser.add_argument('--img_root',    required=True,
                        help='Root directory for RGB images')
    parser.add_argument('--gt_root',     required=True,
                        help='Root directory for ground-truth depths')
    parser.add_argument('--h5_path',     required=True,
                        help='HDF5 file with fused depths')
    parser.add_argument('--show_image',  action='store_true',
                        help='Display RGB image')
    args = parser.parse_args()

    # Initialize loader
    ds = KittiGTSample(
        splits_root=args.splits_root,
        split=args.split,
        img_root=args.img_root,
        gt_root=args.gt_root,
        show_image=args.show_image
    )
    N = len(ds)

    # Open fused depths
    h5f = h5py.File(args.h5_path, 'r')
    dset = h5f['depth']

    # Pick random sample
    idx = random.randrange(N)
    sample = ds[idx]
    gt = sample['gt']         # (H,W)
    mask = sample['mask']     # (H,W)
    img_np = sample['image']  # or None
    pred = dset[idx].astype(np.float32)
    h5f.close()

    # Rescale pred to match gt size
    if pred.ndim == 2:
        pred = np.expand_dims(pred, axis=0)  # (1,H,W)
        pred = np.clip(pred, 1e-3, 80.0)      # (1,H,W)
        pred = np.squeeze(pred)                # (H,W)
        if pred.shape != gt.shape:
            pred = np.array(Image.fromarray(pred).resize(gt.shape[::-1], Image.BILINEAR))
    
    # Plot
    rows = 2 if args.show_image else 1
    fig, axes = plt.subplots(rows, 2, figsize=(15, 5*rows))

    # RGB
    if args.show_image:
        ax = axes[0][0]
        ax.imshow(img_np)
        ax.set_title('RGB Image')
        ax.axis('off')
    # GT depth
    ax = axes[1][0]
    ax.imshow(np.where(mask, gt, np.nan), cmap='plasma', vmin=0, vmax=80)
    ax.set_title('Ground Truth Depth')
    ax.axis('off')
    # Pred depth
    ax = axes[0][1]
    ax.imshow(pred, cmap='plasma', vmin=0, vmax=80)
    ax.set_title('Fused Prediction')
    ax.axis('off')
    # Error heatmap
    err = np.zeros_like(gt)
    err[mask] = np.abs(pred[mask] - gt[mask])
    ax = axes[1][1]
    ax.imshow(err, cmap='inferno', vmin=0, vmax=np.nanpercentile(err, 95))
    ax.set_title('Absolute Error')
    ax.axis('off')

    plt.tight_layout()
    plt.show()
