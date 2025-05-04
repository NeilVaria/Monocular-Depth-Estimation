#!/usr/bin/env python3
# teacher_scaler.py

import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets.kitti_ensemble_pt import KittiEnsembleDataset


def compute_scales_shifts(dataset, batch_size, num_workers, ridge=1e-6, debug=False):
    """
    Compute global scale (a) and shift (b) for each teacher depth map
    by solving ridge-regularized least-squares on sparse KITTI GT.
    Handles NaNs in teacher outputs by masking them out per-teacher.
    If debug=True, prints intermediate stats for verification.
    Returns:
      a, b: torch.Tensor of shape (num_teachers,), dtype float32
    """
    # determine number of teachers from first sample
    sample0 = dataset[0]
    num_t = sample0['teachers'].shape[0]

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    # double-precision accumulators per teacher
    sum_p2 = torch.zeros(num_t, dtype=torch.float64)
    sum_p  = torch.zeros(num_t, dtype=torch.float64)
    sum_pg = torch.zeros(num_t, dtype=torch.float64)
    sum_g  = torch.zeros(num_t, dtype=torch.float64)
    sum_m  = torch.zeros(num_t, dtype=torch.float64)

    first = True
    for batch_idx, batch in enumerate(tqdm(loader, desc="Calibrating teachers", unit="batch")):
        teachers = batch['teachers'].double()  # (B,num_t,H,W)
        gt       = batch['gt'].double()        # (B,H,W)
        mask     = batch['mask'].double()      # (B,H,W)
        mask_exp = mask.unsqueeze(1)           # (B,1,H,W)

        for i in range(num_t):
            p = teachers[:, i:i+1]             # (B,1,H,W)
            valid = (~torch.isnan(p)).double() # 1 where teacher has finite value
            m_i = mask_exp * valid             # (B,1,H,W)

            # debug first batch behavior
            if debug and first and batch_idx == 0:
                valid_pix = m_i.sum().item()
                finite_vals = p[m_i.bool()]
                print(f"[Debug] Teacher {i} first-batch: valid_pts={valid_pix}")
                if finite_vals.numel() > 0:
                    print(f"  min={finite_vals.min().item():.4f}, max={finite_vals.max().item():.4f}")
                else:
                    print("  no finite points")

            # accumulators
            sum_m[i]  += m_i.sum()
            sum_g[i]  += (gt.unsqueeze(1) * m_i).sum()
            sum_p2[i] += (p * p * m_i).sum()
            sum_p[i]  += (p * m_i).sum()
            sum_pg[i] += (p * m_i * gt.unsqueeze(1)).sum()

        first = False

    if debug:
        print("--- Debug: accumulator sums per teacher ---")
        for i in range(num_t):
            print(f"Teacher {i}: sum_m={sum_m[i].item():.4e}, sum_g={sum_g[i].item():.4e}")
            print(f"  sum_p={sum_p[i].item():.4e}, sum_p2={sum_p2[i].item():.4e}, sum_pg={sum_pg[i].item():.4e}")


    # build normal equations A [a;b] = B for each teacher
    # where a = scale, b = shift
    A = torch.stack([
        torch.stack([sum_p2, sum_p ], dim=1), # sum_p2 = sum of squared teacher depths, sum_p = sum of teacher depths
        torch.stack([sum_p,  sum_m ], dim=1)  # sum_m = sum of valid pixels in ground truth
    ], dim=2) 

    # ridge regularization calculation
    A[:, 0, 0] += ridge
    A[:, 1, 1] += ridge

    B = torch.stack([sum_pg, sum_g], dim=1)  

    # find a, b by solving A [a;b] = B with torch.linalg.solve
    ab = torch.linalg.solve(A, B)           
    a = ab[:, 0]
    b = ab[:, 1]

    # fallback for null teachers
    for i in range(num_t):
        if sum_m[i] == 0 or torch.isnan(a[i]) or torch.isnan(b[i]):
            a[i] = 1.0
            b[i] = 0.0

    if debug:
        print("--- Debug: solved a, b ---")
        for i in range(num_t):
            print(f"Teacher {i}: a={a[i].item():.4f}, b={b[i].item():.4f}")

    return a.float(), b.float()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute teacher depth scale and shift with debug prints"
    )
    parser.add_argument(
        "--data_path", required=True,
        help="Root KITTI folder containing ground_truths/"
    )
    parser.add_argument(
        "--split", required=True,
        help="Monodepth split name (e.g. eigen_zhou)"
    )
    parser.add_argument(
        "--teacher_dirs", nargs=2, required=True,
        help="Two directories with teacher outputs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=4,
        help="Batch size for calibration DataLoader"
    )
    parser.add_argument(
        "--num_workers", type=int, default=4,
        help="Number of DataLoader workers"
    )
    parser.add_argument(
        "--out", default="scales_shifts.pt",
        help="Output path for scales and shifts"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable debug prints"
    )
    args = parser.parse_args()

    ds = KittiEnsembleDataset(
        data_path    = args.data_path,
        split        = args.split,
        teacher_dirs = args.teacher_dirs,
        transform    = None
    )

    a, b = compute_scales_shifts(
        ds, args.batch_size, args.num_workers, debug=args.debug
    )
    print("Final Scales (a):", a.tolist())
    print("Final Shifts (b):", b.tolist())
    torch.save({"a": a, "b": b}, args.out)
    print(f"Saved to {args.out}")
