#!/usr/bin/env python3
"""
Evaluate fused depth maps stored in HDF5 and display a montage of 8 random maps.
Computes standard KITTI Eigen metrics: abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3.
"""
import argparse
import os
import h5py
import numpy as np
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
from datasets.kitti_ensemble_pt import KittiEnsembleDataset

def compute_errors(gt, pred):
    mask = gt > 0
    gt_valid   = gt[mask]
    pred_valid = np.clip(pred[mask], 1e-3, 80.0)
    thresh = np.maximum(gt_valid / pred_valid, pred_valid / gt_valid)
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25**2).mean()
    a3 = (thresh < 1.25**3).mean()
    rmse      = np.sqrt(np.mean((gt_valid - pred_valid)**2))
    rmse_log  = np.sqrt(np.mean((np.log(gt_valid) - np.log(pred_valid))**2))
    abs_rel   = np.mean(np.abs(gt_valid - pred_valid) / gt_valid)
    sq_rel    = np.mean((gt_valid - pred_valid)**2 / gt_valid)
    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3

if __name__ == '__main__':
    parser = argparse.ArgumentParser("Evaluate fused depths in HDF5 and show montage of 8 maps")
    parser.add_argument('--data_path', required=True, help='KITTI root (for GT)')
    parser.add_argument('--split',     required=True, help='Monodepth split (eigen_zhou)')
    parser.add_argument('--h5_path',   required=True, help='HDF5 file with fused depths')
    parser.add_argument('--teacher_dirs', nargs='+', required=True, help='Teacher dirs (for GT loading)')
    parser.add_argument('--visualize', action='store_true', help='Show montage of 8 random maps')
    parser.add_argument('--out_file',  default=None, help='Optional file to save metrics')
    args = parser.parse_args()

    # Load GT dataset
    ds = KittiEnsembleDataset(
        data_path    = args.data_path,
        split        = args.split,
        teacher_dirs = args.teacher_dirs,
        transform    = None
    )
    N = len(ds)

    h5f  = h5py.File(args.h5_path,'r')
    dset = h5f['depth']      # shape (N,H,W), dtype float16
    N = dset.shape[0]
    frac = 0.10                 # 10 %
    K    = max(1, int(N * frac))
    selected_idxs = sorted(random.sample(range(N), K))

    metrics = np.zeros(7, dtype=np.float64)
    vis_maps = []

    for idx in tqdm(selected_idxs, desc=f"Evaluating {frac*100:.0f}% subset"):
        pred = dset[idx].astype(np.float32)   # one I/O per sample
        sample = ds[idx]
        gt     = sample['gt'].squeeze(0).numpy()
        errs   = compute_errors(gt, pred)
        metrics += np.array(errs)

        if args.visualize and len(vis_maps) < 8:
            mask = sample['mask'].squeeze(0).numpy().astype(bool)
            disp = np.where(mask, pred, np.nan)
            vis_maps.append(disp)

    h5f.close()

    metrics /= K

    names = ['abs_rel','sq_rel','rmse','rmse_log','a1','a2','a3']
    print('=== KITTI Depth Metrics ===')
    for n,v in zip(names, metrics):
        print(f'{n:8s}: {v:.4f}')

    if args.out_file:
        with open(args.out_file, 'w') as f:
            f.write('=== KITTI Depth Metrics ===\n')
            for n,v in zip(names, metrics):
                f.write(f'{n:8s}: {v:.4f}\n')
        print(f'Saved metrics to {args.out_file}')

    # Montage visualization
    if args.visualize:
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for ax, disp in zip(axes.ravel(), vis_maps):
            im = ax.imshow(disp, cmap='plasma', vmin=0, vmax=80)
            ax.axis('off')
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6)
        plt.suptitle('Random FusionNet Predictions')
        plt.tight_layout()
        plt.show()
