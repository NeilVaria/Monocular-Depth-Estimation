"""Benchmark student forward passes after loading images and warming up the model."""

import argparse
import time

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from depth_kd.data.eigen import KittiEigenTestDataset
from depth_kd.students import STUDENTS, load_student


def main():
    p = argparse.ArgumentParser(description="Measure pure model forward time on KITTI Eigen split")
    p.add_argument("--model", choices=STUDENTS, default="mobilenet_v3")
    p.add_argument("--ckpt", required=True, help="path to .pth/.ckpt")
    p.add_argument("--data_path", required=True, help="root of KITTI raw data")
    p.add_argument("--split", default="eigen", help="which Monodepth split to use")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_student(args.model, args.ckpt).to(device).eval()

    ds = KittiEigenTestDataset(args.data_path, split=args.split, load_depth=False)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )

    # --- Pre-load all images into a list of CUDA tensors ---
    print("Preloading all images into memory…")
    all_imgs = []
    for batch in tqdm(loader, desc="Loading"):
        imgs = batch["image"].to(device, non_blocking=True)
        all_imgs.append(imgs)
    total_images = sum(img.shape[0] for img in all_imgs)
    print(f"  Loaded {total_images} images into memory.")

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize()

    # --- Warm-up ---
    print("Warming up model…")
    with torch.no_grad():
        for imgs in all_imgs[:10]:
            _ = model(imgs)
    synchronize()

    # --- Timed forward passes on the in-memory list ---
    print("Measuring forward time over in-memory dataset…")
    total_time = 0.0
    with torch.no_grad():
        for imgs in tqdm(all_imgs, desc="Inferencing"):
            synchronize()
            t0 = time.time()
            _ = model(imgs)
            synchronize()
            t1 = time.time()
            total_time += t1 - t0

    print(f"\nForward pass only: {total_time:.4f}s for {total_images} images")
    print(f"Average per image: {total_time / total_images:.6f}s")


if __name__ == "__main__":
    main()
