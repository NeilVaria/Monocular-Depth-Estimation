#!/usr/bin/env python3
"""
Run FusionNet inference over KITTI and store fused depth maps in a single HDF5 file.
"""
import argparse
import os
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from datasets.kitti_ensemble_pt import KittiEnsembleDataset
from models.fusionNet import MixtureOfExpertsFusionNet as FusionNet
from tqdm import tqdm

def infer_to_h5(args):
    # 1) Dataset & DataLoader
    ds = KittiEnsembleDataset(
        data_path    = args.data_path,
        split        = args.split,
        teacher_dirs = args.teacher_dirs,
        transform    = None
    )
    loader = DataLoader(
        ds, batch_size=args.bs, shuffle=False,
        num_workers=args.workers, pin_memory=True
    )

    # 2) Calibration
    ck = torch.load(args.calib, map_location='cpu')
    num_t = len(args.teacher_dirs)
    a = ck['a'].view(1, num_t, 1, 1)
    b = ck['b'].view(1, num_t, 1, 1)

    # 3) Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FusionNet(in_channels=num_t).to(device)
    ckpt = torch.load(args.ckpt, map_location='cpu')
    stripped = {k.replace("_orig_mod.", ""): v for k,v in ckpt.items()}
    model.load_state_dict(stripped, strict=False)
    if isinstance(ckpt, dict) and 'model_state' in ckpt:
        model.load_state_dict(stripped['model_state'])
    else:
        model.load_state_dict(stripped)


    model.eval()

    # 4) Prepare HDF5
    # determine dataset size and map dims
    N = len(ds)
    # peek first sample to get shape
    sample = ds[0]
    # forward through teachers to get H,W
    T0 = sample['teachers']  # (num_t,H,W)
    H, W = T0.shape[1], T0.shape[2]
    os.makedirs(os.path.dirname(args.out_h5) or '.', exist_ok=True)
    h5f = h5py.File(args.out_h5, 'w')
    dset = h5f.create_dataset(
        'depth', shape=(N, H, W), dtype='float16',
        chunks=(1, H, W), compression=None
    )

    # move calibration to device
    a = a.to(device)
    b = b.to(device)

    # 5) Inference loop
    idx = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Inferencing to HDF5", unit="batch"):
            teachers = batch['teachers'].to(device)
            # calibrate
            inp = a * teachers + b    # (B,num_t,H,W)
            # forward
            pred = model(inp, inp)    # (B,1,H,W)
            pred = pred.clamp(min=1e-3, max=80.0)
            # remove channel dim
            pred = pred.squeeze(1)     # (B,H,W)
            # convert to CPU numpy, float16
            arr = pred.cpu().numpy().astype(np.float16)
            B = arr.shape[0]
            # write each to HDF5
            dset[idx:idx+B, :, :] = arr
            idx += B

    h5f.close()
    print(f"Saved fused depths to {args.out_h5}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Infer FusionNet and save depths to HDF5")
    parser.add_argument("--data_path",    required=True,
                        help="KITTI root with ground_truths/")
    parser.add_argument("--split",        required=True,
                        help="Monodepth2 split name, e.g. eigen_zhou")
    parser.add_argument("--teacher_dirs", nargs='+', required=True,
                        help="List of teacher output dirs (e.g. data/depth_pro data/depth_anything)")
    parser.add_argument("--calib",        required=True,
                        help="Path to scales_shifts.pt for these teachers")
    parser.add_argument("--ckpt",         required=True,
                        help="Path to trained fusion checkpoint (.ckpt/.pth)")
    parser.add_argument("--out_h5",       required=True,
                        help="Output HDF5 file path (e.g. fused_depths.h5)")
    parser.add_argument("--bs",           type=int, default=4,
                        help="Batch size for inference")
    parser.add_argument("--workers",      type=int, default=2,
                        help="Number of DataLoader workers")
    args = parser.parse_args()
    infer_to_h5(args)
