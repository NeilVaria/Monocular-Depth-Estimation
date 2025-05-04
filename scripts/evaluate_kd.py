#!/usr/bin/env python
"""
evaluate_kd_extended.py

Run your distilled student on the KITTI Eigen test split,
compute standard depth metrics plus additional benchmark metrics
(SILog, sqErrorRel%, absErrorRel%, iRMSE) against the GT .npz,
and dump per‐frame predictions as colorized JPGs.
Also measures average inference time per image.
"""
import os, time, argparse
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm.auto import tqdm
import cv2

# --- inline readlines to avoid conflicting `utils` modules ---
def readlines(path):
    with open(path, 'r') as f:
        return [l.strip() for l in f.readlines()]

# --- metrics from Monodepth2 / Eigen ---
def compute_errors(gt, pred):
    mask = gt > 0
    gt   = gt[mask]
    pred = pred[mask]
    pred = np.clip(pred, 1e-3, 80.0)

    # Threshold metrics
    thresh = np.maximum(gt / pred, pred / gt)
    a1 = (thresh < 1.25   ).mean()
    a2 = (thresh < 1.25**2).mean()
    a3 = (thresh < 1.25**3).mean()

    # RMSE metrics
    rmse     = np.sqrt(np.mean((gt - pred)**2))
    rmse_log = np.sqrt(np.mean((np.log(gt) - np.log(pred))**2))

    # Absolute relative error + squared relative error
    abs_rel = np.mean(np.abs(gt - pred) / gt)
    sq_rel  = np.mean((gt - pred)**2 / gt)
    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3

# --- additional benchmark metrics ---
def compute_benchmark_metrics(gt, pred):
    mask = gt > 0
    gt   = gt[mask]
    pred = pred[mask]
    pred = np.clip(pred, 1e-3, 80.0)

    # Scale-Invariant Log Error (×100)
    d = np.log(pred) - np.log(gt)
    silog = np.sqrt(np.mean(d**2) - (np.mean(d))**2) * 100.0

    # Relative absolute error (%)
    absErrorRel = np.mean(np.abs(gt - pred) / gt) * 100.0

    # Relative squared error (%)
    sqErrorRel = np.mean((gt - pred)**2 / (gt**2)) * 100.0

    # iRMSE in [1/km]
    irmse = np.sqrt(np.mean((1.0/gt - 1.0/pred)**2)) * 1000.0
    return silog, absErrorRel, sqErrorRel, irmse

# -----------------------------------------------------------------------------
class KittiEigenTestDataset(Dataset):
    def __init__(self, data_path, split="eigen", transform=None):
        self.data_path = data_path
        mono_root = os.path.join(os.path.dirname(__file__), "..", "monodepth", "splits")
        split_dir = os.path.join(mono_root, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Split dir not found: {split_dir}")

        lines = readlines(os.path.join(split_dir, "test_files.txt"))
        self.samples = [l.split() for l in lines]

        npz_path = os.path.join(split_dir, "gt_depths.npz")
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"gt_depths.npz not found in {split_dir}")
        self.gt_data = np.load(npz_path)

        self.transform = transform or transforms.Compose([
            transforms.Resize((364,1242)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        folder, frame_id, side = self.samples[idx]
        frame_id = int(frame_id)
        cam = "image_02" if side=="l" else "image_03"
        img_path = os.path.join(self.data_path, folder, f"{cam}/data/{frame_id:010d}.jpg")
        img = Image.open(img_path).convert("RGB")
        inp = self.transform(img)

        key = f"depth_{idx:05d}"
        gt  = self.gt_data[key].astype(np.float32)
        gt  = torch.from_numpy(gt).unsqueeze(0)

        return {"image": inp, "gt": gt, "path": img_path}

# -----------------------------------------------------------------------------
def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the UNet model instead of the ResNet model
    from models.student_wf import StudentResNet50FeatKD
    model = StudentResNet50FeatKD(pretrained=True).to(device, memory_format=torch.channels_last)

    
    state = torch.load(args.ckpt, map_location='cpu')
    # Remove the "_orig_mod." prefix if it exists in state dict keys
    stripped = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(stripped, strict=False)
    model.eval()

    ds     = KittiEigenTestDataset(args.data_path, split=args.split)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    # allocate accumulators: 7 original + 4 new
    metrics = np.zeros(11, dtype=np.float64)
    N = 0
    total_infer_time = 0.0

    # Add stats collectors
    pred_stats = {
        "min": float('inf'),
        "max": float('-inf'),
        "mean": 0.0,
        "median_vals": [],
        "depth_ranges": [0, 0, 0, 0, 0]  # 0-10m, 10-20m, 20-40m, 40-80m, >80m
    }
    
    gt_stats = {
        "min": float('inf'),
        "max": float('-inf'),
        "mean": 0.0,
        "median_vals": [],
        "depth_ranges": [0, 0, 0, 0, 0]  # 0-10m, 10-20m, 20-40m, 40-80m, >80m
    }

    os.makedirs(args.out_dir, exist_ok=True)

    for batch in tqdm(loader, desc="Evaluating"):
        img  = batch["image"].to(device)
        gt_t = batch["gt"].to(device)
        path = batch["path"][0]

        # measure inference time
        
        with torch.no_grad():
            # For UNet model, modify the forward call
            start_t = time.time()
            pred = model(img)
            end_t = time.time()
            pred = F.interpolate(pred, size=gt_t.shape[-2:], mode="bilinear", align_corners=False)
            
            
        infer_dur = end_t - start_t
        total_infer_time += infer_dur

        pred_np = pred.squeeze(0).squeeze(0).cpu().numpy()
        gt_np = gt_t.squeeze().cpu().numpy()

        # Calculate statistics for valid depth values
        gt_mask = gt_np > 0
        valid_pred = pred_np[gt_mask]
        valid_gt = gt_np[gt_mask]
        
        # Update prediction stats
        pred_min = valid_pred.min()
        pred_max = valid_pred.max()
        pred_mean = valid_pred.mean()
        pred_median = np.median(valid_pred)
        
        pred_stats["min"] = min(pred_stats["min"], pred_min)
        pred_stats["max"] = max(pred_stats["max"], pred_max)
        pred_stats["mean"] += pred_mean
        pred_stats["median_vals"].append(pred_median)
        
        # Count depth ranges for predictions
        for i, (start, end) in enumerate([(0,10), (10,20), (20,40), (40,80)]):
            pred_stats["depth_ranges"][i] += np.sum((valid_pred >= start) & (valid_pred < end))
        pred_stats["depth_ranges"][4] += np.sum(valid_pred >= 80)
        
        # Update GT stats
        gt_min = valid_gt.min()
        gt_max = valid_gt.max()
        gt_mean = valid_gt.mean()
        gt_median = np.median(valid_gt)
        
        gt_stats["min"] = min(gt_stats["min"], gt_min)
        gt_stats["max"] = max(gt_stats["max"], gt_max)
        gt_stats["mean"] += gt_mean
        gt_stats["median_vals"].append(gt_median)
        
        # Count depth ranges for GT
        for i, (start, end) in enumerate([(0,10), (10,20), (20,40), (40,80)]):
            gt_stats["depth_ranges"][i] += np.sum((valid_gt >= start) & (valid_gt < end))
        gt_stats["depth_ranges"][4] += np.sum(valid_gt >= 80)

        silog, absER, sqER, irmse = compute_benchmark_metrics(gt_np, pred_np)
        errs7 = compute_errors(gt_np, pred_np)
        metrics += np.array([*errs7, silog, absER, sqER, irmse])
        N += 1

        # dump colormap
        pred_clipped = np.clip(pred_np, 1e-3, 80.0)
        mn, mx = pred_clipped.min(), pred_clipped.max()
        depth8 = ((pred_clipped - mn)/(mx-mn)*255.0).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth8, cv2.COLORMAP_PLASMA)
        rel = os.path.relpath(path, args.data_path)
        out_name = rel.replace(os.sep, "_")
        cv2.imwrite(os.path.join(args.out_dir, out_name), depth_color)

    # Calculate final stats
    pred_stats["mean"] /= N
    gt_stats["mean"] /= N
    pred_stats["median"] = np.median(pred_stats["median_vals"])
    gt_stats["median"] = np.median(gt_stats["median_vals"])
    
    # Calculate depth range percentages
    total_pred_pixels = sum(pred_stats["depth_ranges"])
    pred_range_pct = [count / total_pred_pixels * 100 for count in pred_stats["depth_ranges"]]
    
    total_gt_pixels = sum(gt_stats["depth_ranges"])
    gt_range_pct = [count / total_gt_pixels * 100 for count in gt_stats["depth_ranges"]]

    mean_m = metrics / N
    names  = ["abs_rel","sq_rel","rmse","rmse_log","a1","a2","a3",
              "SILog","absErrorRel(%)","sqErrorRel(%)","iRMSE(1/km)"]
    print(f"\n=== Results on {N} images ===")
    for name, val in zip(names, mean_m):
        print(f"{name:<16s}: {val:.4f}")
    print(f"Average inference time per image: {total_infer_time/N:.4f}s")
    
    # Print depth statistics
    print("\n=== Prediction Statistics ===")
    print(f"Min depth:    {pred_stats['min']:.2f}m")
    print(f"Max depth:    {pred_stats['max']:.2f}m")
    print(f"Mean depth:   {pred_stats['mean']:.2f}m")
    print(f"Median depth: {pred_stats['median']:.2f}m")
    print(f"Depth ranges (%): 0-10m: {pred_range_pct[0]:.1f}%, 10-20m: {pred_range_pct[1]:.1f}%, "
          f"20-40m: {pred_range_pct[2]:.1f}%, 40-80m: {pred_range_pct[3]:.1f}%, >80m: {pred_range_pct[4]:.1f}%")
    
    print("\n=== Ground Truth Statistics ===")
    print(f"Min depth:    {gt_stats['min']:.2f}m")
    print(f"Max depth:    {gt_stats['max']:.2f}m")
    print(f"Mean depth:   {gt_stats['mean']:.2f}m")
    print(f"Median depth: {gt_stats['median']:.2f}m")
    print(f"Depth ranges (%): 0-10m: {gt_range_pct[0]:.1f}%, 10-20m: {gt_range_pct[1]:.1f}%, "
          f"20-40m: {gt_range_pct[2]:.1f}%, 40-80m: {gt_range_pct[3]:.1f}%, >80m: {gt_range_pct[4]:.1f}%")

    if args.out_file:
        with open(args.out_file, "w") as f:
            f.write(f"Results on split '{args.split}'\n")
            for name, val in zip(names, mean_m):
                f.write(f"{name:<16s}: {val:.4f}\n")
            f.write(f"Avg inference time_per_img: {total_infer_time/N:.4f}s\n")
            
            # Write depth statistics
            f.write("\n=== Prediction Statistics ===\n")
            f.write(f"Min depth:    {pred_stats['min']:.2f}m\n")
            f.write(f"Max depth:    {pred_stats['max']:.2f}m\n")
            f.write(f"Mean depth:   {pred_stats['mean']:.2f}m\n")
            f.write(f"Median depth: {pred_stats['median']:.2f}m\n")
            f.write(f"Depth ranges (%): 0-10m: {pred_range_pct[0]:.1f}%, 10-20m: {pred_range_pct[1]:.1f}%, "
                  f"20-40m: {pred_range_pct[2]:.1f}%, 40-80m: {pred_range_pct[3]:.1f}%, >80m: {pred_range_pct[4]:.1f}%\n")
            
            f.write("\n=== Ground Truth Statistics ===\n")
            f.write(f"Min depth:    {gt_stats['min']:.2f}m\n")
            f.write(f"Max depth:    {gt_stats['max']:.2f}m\n")
            f.write(f"Mean depth:   {gt_stats['mean']:.2f}m\n")
            f.write(f"Median depth: {gt_stats['median']:.2f}m\n")
            f.write(f"Depth ranges (%): 0-10m: {gt_range_pct[0]:.1f}%, 10-20m: {gt_range_pct[1]:.1f}%, "
                  f"20-40m: {gt_range_pct[2]:.1f}%, 40-80m: {gt_range_pct[3]:.1f}%, >80m: {gt_range_pct[4]:.1f}%\n")
            
        print(f"Saved summary to {args.out_file}")

# -----------------------------------------------------------------------------
if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",      required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--split",     default="eigen", choices=["eigen","eigen_benchmark"])
    p.add_argument("--out_dir",   default="predictions_jpg")
    p.add_argument("--out_file",  default=None)
    args = p.parse_args()
    evaluate(args)
