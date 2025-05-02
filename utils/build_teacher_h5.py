#!/usr/bin/env python3
import argparse
from pathlib import Path
import h5py
import torch
from tqdm import tqdm
from datasets.kitti import KittiEigenDataset
import torch.nn.functional as F

def pack_teacher_h5(data_path: Path,
                    pt_root:    Path,
                    split:      str,
                    out_h5:     Path):
    # --- build a dataset that loads exactly the same PT files in split order ---
    ds = KittiEigenDataset(
        data_path=str(data_path),
        split=split,
        transform=lambda x: x,          # no-op
        depth_dir=str(pt_root),
        feature_dir=str(pt_root),
    )

    N = len(ds)
    print(f"Found {N} samples in split '{split}' → packing into {out_h5}")

    # peek at sample0 to get shapes + layer‐names
    sample0 = ds[0]
    depth0 = sample0['depth']          # Tensor shape: (1,H,W) or (H,W)
    depth0 = depth0.squeeze(0).cpu().numpy()
    H, W  = depth0.shape

    feat0 = sample0['features']        # dict layer_i → Tensor (C_i,H_i,W_i)
    layers = sorted(feat0.keys())
    feat_shapes = {L: tuple(feat0[L].shape) for L in layers}

    # open HDF5 and create all datasets
    with h5py.File(out_h5, 'w') as f:
        # depth: (N,H,W)
        f.create_dataset('depth',
                         shape=(N, H, W),
                         dtype=depth0.dtype,
                         chunks=(1, H, W),
                         compression='lzf')
        # features group
        grp = f.create_group('features')
        for L in layers:
            C, Hf, Wf = feat_shapes[L]
            grp.create_dataset(f'{L}',
                               shape=(N, C, Hf, Wf),
                               dtype=feat0[L].cpu().numpy().dtype,
                               chunks=(1, C, Hf, Wf),
                               compression='lzf')

        # now actually fill them
        for i, sample in enumerate(tqdm(ds, total=N, desc="Packing into HDF5")):
            # load and (if necessary) resize depth to our canonical H×W
            d_t = sample['depth']
            # ensure shape is [1,1,h,w]
            if d_t.dim()==2:
                d_t = d_t.unsqueeze(0).unsqueeze(0)
            elif d_t.dim()==3:
                d_t = d_t.unsqueeze(0)
            # now d_t is (1,1,h',w')
            if d_t.shape[-2:] != (H, W):
                d_t = F.interpolate(d_t, size=(H, W),
                                    mode='bilinear', align_corners=False)
            d = d_t.squeeze().cpu().numpy()
            f['depth'][i, ...] = d

            feats = sample['features']
            for L in layers:
                arr_t = feats[L]
                # convert to (1,C,Hf,Wf) so we can resize if needed
                arr_t = arr_t.unsqueeze(0).float()
                C, Hf0, Wf0 = feat_shapes[L]
                if arr_t.shape[-2:] != (Hf0, Wf0):
                    arr_t = F.interpolate(arr_t, size=(Hf0, Wf0),
                                          mode='bilinear', align_corners=False)
                arr = arr_t.squeeze(0).cpu().numpy()
                grp[L][i, ...] = arr

    print("✅ done.")

if __name__ == '__main__':
    p = argparse.ArgumentParser(
        description="Pack a teacher's .pt depth+features into one HDF5"
    )
    p.add_argument('--data_path',  type=Path, required=True,
                   help="root of KITTI raw images (for splits)")
    p.add_argument('--pt_root',    type=Path, required=True,
                   help="root where you saved depth/…pt and features/…pt")
    p.add_argument('--split',      type=str, default='eigen_zhou',
                   choices=['eigen_zhou','eigen_full'])
    p.add_argument('--out_h5',     type=Path, required=True,
                   help="output HDF5 path, e.g. zoe_train.h5")
    args = p.parse_args()

    pack_teacher_h5(args.data_path, args.pt_root, args.split, args.out_h5)
