#!/usr/bin/env python
"""
Simple output-level knowledge-distillation training script.

 * Student: ResNet-50 → 1-channel depth (models/student_resnet50_depth.py)
 * Teacher depth targets are pre-generated & stored in pseudo_depth_dir/depth
 * Loss  : L1(student_depth, teacher_depth)
 * Early stopping on validation L1 with patience P
"""

import os, sys, argparse, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torch.cuda.amp import autocast, GradScaler
from tqdm.auto import tqdm
import csv

# Ensure project root in path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from datasets.kitti import KittiEigenDataset
from models.student import StudentResNet50Depth

# ---------- Early-stopping helper ---------- #
class EarlyStopping:
    def __init__(self, patience: int = 7, min_delta: float = 0.0):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_score = None
        self.counter    = 0
        self.should_stop = False

    def step(self, metric: float):
        if self.best_score is None or metric < self.best_score - self.min_delta:
            self.best_score = metric
            self.counter    = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop

# ---------- Training & validation loops ---------- #
def run_epoch(model, loader, device, optim=None, scaler=None, sched=None, epoch=None, phase="train"):
    """
    Runs one epoch (training if optim/scaler provided, else validation).
    If sched is provided and phase=='train', step the scheduler per batch.
    """
    is_train = optim is not None
    model.train(mode=is_train)

    running_l1 = 0.0
    num_items  = 0

    desc = f"Epoch {epoch:02d} [{phase}]"
    loop = tqdm(loader, desc=desc, leave=True, dynamic_ncols=True)
    for i, batch in enumerate(loop):
        img   = batch["image"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda"):
            pred = model(img)
            loss = F.l1_loss(pred, depth)

        if is_train:
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            # step the OneCycle scheduler here
            if sched is not None:
                sched.step()

        running_l1 += loss.item() * img.size(0)
        num_items  += img.size(0)

        loop.set_postfix(loss=f"{loss.item():.4f}")

    return running_l1 / num_items

# ---------- Main ---------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True,
                        help="Root of raw KITTI data (same as teacher)")
    parser.add_argument("--depth_dir", required=True,
                        help="Root dir containing teacher depth tensors under depth/… (.pt files)")
    parser.add_argument("--feature_dir", default=None,
                        help="(optional) Root dir containing teacher feature tensors under features/… (.pt files)")
    parser.add_argument("--split", default="eigen_zhou")
    parser.add_argument("--out_dir", default="student_ckpts")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5,
                        help="Early-stopping patience")
    parser.add_argument("--val_frac", type=float, default=0.1)
    args = parser.parse_args()

    # --- dataset & dataloaders --- #
    tfm = transforms.Compose([
        transforms.Resize((364, 1242)),        # match teacher depth resolution
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std=[0.229,0.224,0.225]),
    ])

    full_set = KittiEigenDataset(
        data_path   = args.data_path,
        split       = args.split,
        transform   = tfm,
        depth_dir   = args.depth_dir,
        feature_dir = args.feature_dir,
    )

    val_len = int(len(full_set) * args.val_frac)
    train_len = len(full_set) - val_len
    train_set, val_set = random_split(
        full_set, [train_len, val_len],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size,
        shuffle=True,  num_workers=8, pin_memory=True,
        persistent_workers=True, prefetch_factor=2
    )
    val_loader   = DataLoader(
        val_set,   batch_size=args.batch_size,
        shuffle=False, num_workers=4, pin_memory=True,
        persistent_workers=True, prefetch_factor=2
    )

    # --- model, optimiser, scheduler --- #
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model  = StudentResNet50Depth().to(device)
    model = torch.compile(model, backend="inductor")

    optim   = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.wd
    )
    steps_per_epoch = len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=args.lr,
        total_steps=args.epochs * steps_per_epoch,
        pct_start=0.1,
        anneal_strategy='cos'
    )

    scaler = torch.GradScaler("cuda")
    stopper = EarlyStopping(patience=args.patience, min_delta=1e-4)

    # --- training loop --- #
    os.makedirs(args.out_dir, exist_ok=True)
    best_path = Path(args.out_dir) / "student_resnet50_depth_best.pth"

    log_path = os.path.join(args.out_dir, "losses.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_l1", "val_l1", "time_s"])

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        # pass sched into run_epoch so it's stepped per batch
        train_l1 = run_epoch(
            model, train_loader, device,
            optim, scaler, sched, epoch, phase="train"
        )
        # validation doesn't use sched
        val_l1   = run_epoch(
            model, val_loader, device,
            epoch=epoch, phase="valid"
        )
        epoch_time = time.time() - t0

        print(f"[{epoch:02d}/{args.epochs}] train L1 {train_l1:.4f} "
              f"val L1 {val_l1:.4f} ({epoch_time:.1f}s)")

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{train_l1:.4f}", f"{val_l1:.4f}", f"{epoch_time:.1f}"])

        if val_l1 <= (stopper.best_score or float("inf")):
            torch.save(model.state_dict(), best_path)
            print(f"New best - model saved to {best_path}")
        if stopper.step(val_l1):
            print("Early stopping triggered.")
            break

    print("Done. Best model:", best_path)


if __name__ == "__main__":
    main()
