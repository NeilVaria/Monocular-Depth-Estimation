#!/usr/bin/env python3
import os
import time
import argparse

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader

import os, time, argparse
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm.auto import tqdm
import cv2


from models.student_mobile_net_v3 import StudentMobileNetV3FeatKD as _model
# from models.student_wf import StudentResNet50FeatKD as _model


def readlines(path):
    with open(path, 'r') as f:
        return [l.strip() for l in f.readlines()]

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


def main():
    p = argparse.ArgumentParser(
        description="Measure pure model forward time on KITTI Eigen split"
    )
    p.add_argument("--ckpt",      required=True, help="path to .pth/.ckpt")
    p.add_argument("--data_path", required=True, help="root of KITTI raw data")
    p.add_argument("--split",     default="eigen_zhou",
                   help="which Monodepth split to use")
    p.add_argument("--batch_size",type=int, default=1)
    p.add_argument("--num_workers",type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Load model ---
    model = _model().to(device)
    state = torch.load(args.ckpt, map_location="cpu")
    # strip any _orig_mod. prefixes
    state = {k.replace("_orig_mod.", ""):v for k,v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()

    ds     = KittiEigenTestDataset(args.data_path, split=args.split)
    loader = DataLoader(ds, batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers,
                        pin_memory=True)

    # --- Pre-load all images into a list of CUDA tensors ---
    print("Preloading all images into memory…")
    all_imgs = []
    for batch in tqdm(loader, desc="Loading"):
        imgs = batch["image"].to(device, non_blocking=True)
        all_imgs.append(imgs)
    total_images = sum(img.shape[0] for img in all_imgs)
    print(f"  Loaded {total_images} images into memory.")

    # --- Warm-up ---
    print("Warming up GPU…")
    with torch.no_grad():
        for imgs in all_imgs[:10]:
            _ = model(imgs)
    torch.cuda.synchronize()

    # --- Timed forward passes on the in-memory list ---
    print("Measuring forward time over in-memory dataset…")
    total_time = 0.0
    with torch.no_grad():
        for imgs in tqdm(all_imgs, desc="Inferencing"):
            torch.cuda.synchronize()
            t0 = time.time()
            _ = model(imgs)
            torch.cuda.synchronize()
            t1 = time.time()
            total_time += (t1 - t0)

    print(f"\nForward pass only: {total_time:.4f}s for {total_images} images")
    print(f"Average per image: {total_time/total_images:.6f}s")


if __name__ == "__main__":
    main()
