#!/usr/bin/env python
"""
evaluate_kd.py

Run your distilled student on the KITTI Eigen test split, compute standard depth
metrics against the ground truth .npz you generated, and dump per‐frame predictions
as colorized JPGs.
"""
import os
import argparse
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

    thresh = np.maximum(gt / pred, pred / gt)
    a1 = (thresh < 1.25   ).mean()
    a2 = (thresh < 1.25**2).mean()
    a3 = (thresh < 1.25**3).mean()

    rmse     = np.sqrt(np.mean((gt - pred)**2))
    rmse_log = np.sqrt(np.mean((np.log(gt) - np.log(pred))**2))

    abs_rel = np.mean(np.abs(gt - pred) / gt)
    sq_rel  = np.mean((gt - pred)**2 / gt)

    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3

# -----------------------------------------------------------------------------
class KittiEigenTestDataset(Dataset):
    def __init__(self, data_path, split="eigen", transform=None):
        self.data_path = data_path
        # monodepth splits folder
        mono_root = os.path.join(os.path.dirname(__file__), "..", "monodepth", "splits")
        split_dir = os.path.join(mono_root, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Split dir not found: {split_dir}")

        lines = readlines(os.path.join(split_dir, "test_files.txt"))
        # each line: "folder frame_id side"
        self.samples = [l.split() for l in lines]

        # load pre‐exported GT
        npz_path = os.path.join(split_dir, "gt_depths.npz")
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"gt_depths.npz not found in {split_dir}")
        self.gt_data = np.load(npz_path)

        # same transforms you trained with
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
        img_path = os.path.join(self.data_path, folder, f"{cam}/data", f"{frame_id:010d}.jpg")
        img = Image.open(imgp:=img_path).convert("RGB")
        inp = self.transform(img)

        key = f"depth_{idx:05d}"
        gt  = self.gt_data[key].astype(np.float32)
        gt  = torch.from_numpy(gt).unsqueeze(0)  # (1,H,W)

        return {
            "image": inp,
            "gt":      gt,
            "path":    imgp,    # so we can name the output file
        }

# -----------------------------------------------------------------------------
def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load model
    from models.student import StudentResNet50Depth
    model = StudentResNet50Depth().to(device)
    state = torch.load(args.ckpt, map_location="cpu")
    # strip any torch.compile wrapping prefix if present:
    stripped = {k.replace("_orig_mod.", ""): v for k,v in state.items()}
    model.load_state_dict(stripped, strict=False)
    model.eval()

    ds     = KittiEigenTestDataset(args.data_path, split=args.split)
    loader = DataLoader(ds,
                        batch_size=1,
                        shuffle=False,
                        num_workers=0,
                        pin_memory=True)

    metrics = np.zeros(7, dtype=np.float64)
    N = 0

    os.makedirs(args.out_dir, exist_ok=True)

    for batch in tqdm(loader, desc="Evaluating"):
        img  = batch["image"].to(device)    # (1,3,364,1242)
        gt   = batch["gt"].to(device)       # (1,1,Hgt,Wgt)
        path = batch["path"][0]             # string

        with torch.no_grad():
            pred = model(img)               # (1,1,364,1242)
            # upsample back to GT size:
            pred = F.interpolate(
                pred,
                size=gt.shape[-2:],
                mode="bilinear",
                align_corners=False
            ).squeeze(0).squeeze(0).cpu().numpy()

        # compute errors
        gt_np = gt.squeeze(0).squeeze(0).cpu().numpy()
        errs  = compute_errors(gt_np, pred)
        metrics += np.array(errs)
        N += 1

        # ---- now dump this prediction as a JPG ----
        # normalize into [0,255]:
        mn, mx = pred.min(), pred.max()
        depth8 = ((pred - mn) / (mx - mn) * 255.0).astype(np.uint8)

        # color-map:
        depth_color = cv2.applyColorMap(depth8, cv2.COLORMAP_PLASMA)

        # write out alongside the images:
        rel = os.path.relpath(path, args.data_path)
        out_name = rel.replace(os.sep, "_").replace(".jpg", ".jpg")
        out_path = os.path.join(args.out_dir, out_name)
        cv2.imwrite(out_path, depth_color)

    # average metrics
    mean_m = metrics / N
    names = ["abs_rel","sq_rel","rmse","rmse_log","a1","a2","a3"]
    result_str = "\n".join(f"{n}: {v:.4f}" for n,v in zip(names, mean_m))

    print(f"\n=== Results on {N} images ===")
    print(result_str)

    if args.out_file:
        with open(args.out_file, "w") as f:
            f.write(f"Results on split '{args.split}'\n")
            f.write(result_str + "\n")
        print(f"Saved summary to {args.out_file}")

# -----------------------------------------------------------------------------
if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",      required=True, help="path to student .pth")
    p.add_argument("--data_path", required=True, help="root of KITTI raw data")
    p.add_argument("--split",     default="eigen", choices=["eigen","eigen_benchmark"])
    p.add_argument("--out_dir",   default="predictions_jpg",
                   help="where to dump colorized predictions")
    p.add_argument("--out_file",  default=None,
                   help="text file to save the scalar metrics")
    args = p.parse_args()
    evaluate(args)
