#!/usr/bin/env python
"""
Feature‑map Knowledge Distillation for ResNet‑50 student

 * Uses teacher depth maps and pre‑computed averaged feature maps,
   but now loaded in the Dataset for maximal parallelism.
 * Buckets 13 teacher maps into 4 groups to match ResNet stages.
 * Loss = L1(depth_pred, teacher_depth)
        + α · Σ_stage MSE(avg_s_feats, avg_t_feats)
"""

import argparse
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm.auto import tqdm

from depth_kd.data.kitti import KittiEigenDataset
from depth_kd.students.resnet50 import StudentResNet50FeatKD

# mapping from ResNet stage → teacher feature indices
stage_to_idxs = {
    "layer1": [0, 1, 2],
    "layer2": [3, 4, 5, 6],
    "layer3": [7, 8, 9],
    "layer4": [10, 11, 12],
}


class EarlyStopping:
    def __init__(self, patience=5, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.should_stop = False

    def step(self, metric: float):
        if self.best_score is None or metric < self.best_score - self.min_delta:
            self.best_score = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def run_epoch(model, loader, device, scaler=None, optim=None, sched=None, alpha=0.1, phase="train"):
    is_train = optim is not None
    model.train(is_train)

    running = 0.0
    total = 0
    pbar = tqdm(loader, desc=f"{phase}", leave=False, dynamic_ncols=True)

    for batch in pbar:
        img = batch["image"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)  # (B,1,364,1242)
        feats = batch.get("features")  # dict of (B,H,W) tensors

        if not is_train:
            torch.set_grad_enabled(False)

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            # forward
            pred, s_feats = model(img, return_feats=True)
            # align sizes
            pred = F.interpolate(pred, size=depth.shape[-2:], mode="bilinear", align_corners=False)
            # depth is already (B,1,364,1242), so we can compute directly
            loss_depth = F.l1_loss(pred, depth)

            # feature KD (vectorized per-stage, per-batch)
            loss_feat = 0.0
            if feats is not None:
                for stage, idxs in stage_to_idxs.items():
                    # gather teacher maps → (B, len(idxs), H_t, W_t)
                    keys = [f"layer_{i}" for i in idxs]
                    t_stack = torch.stack([feats[k] for k in keys], dim=1).to(device)
                    t_bucket = t_stack.flatten(1, -3).float().mean(1, keepdim=True)
                    # student map → (B,1,H_s,W_s)
                    s = s_feats[stage].mean(1, keepdim=True)
                    # resize teacher → student spatial dims
                    t_rs = F.interpolate(
                        t_bucket, size=s.shape[-2:], mode="bilinear", align_corners=False
                    )
                    loss_feat += F.mse_loss(s, t_rs)

            loss = loss_depth + alpha * loss_feat

        if is_train:
            scaler.scale(loss).backward()
            previous_scale = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            # A scale drop means AMP skipped this optimiser update.
            if sched is not None and scaler.get_scale() >= previous_scale:
                sched.step()

        running += loss_depth.item() * img.size(0)
        total += img.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

        if not is_train:
            torch.set_grad_enabled(True)

    return running / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True, help="root of KITTI raw images")
    parser.add_argument(
        "--depth_dir",
        required=True,
        help="teacher depth & features live under this root (depth/, features/)",
    )
    parser.add_argument("--split", default="eigen_zhou")
    parser.add_argument("--out_dir", default="outputs/features")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.1, help="weight for feature KD")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    args = parser.parse_args()

    # transforms
    tfm = transforms.Compose(
        [
            transforms.Resize((364, 1242)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    # dataset & split — now passing both depth_dir & feature_dir
    full_ds = KittiEigenDataset(
        data_path=args.data_path,
        split=args.split,
        transform=tfm,
        depth_dir=args.depth_dir,
        feature_dir=args.depth_dir,  # same root for depth/ & features/
    )
    n_val = int(len(full_ds) * args.val_frac)
    train_ds, val_ds = random_split(
        full_ds, [len(full_ds) - n_val, n_val], generator=torch.Generator().manual_seed(42)
    )

    # heavier prefetching
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers else None,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model = StudentResNet50FeatKD().to(device)
    if args.compile:
        model = torch.compile(model)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=args.lr,
        total_steps=args.epochs * steps_per_epoch,
        pct_start=0.1,
        anneal_strategy="cos",
    )
    scaler = torch.GradScaler("cuda", init_scale=256.0, enabled=device.type == "cuda")
    stopper = EarlyStopping(patience=args.patience)

    os.makedirs(args.out_dir, exist_ok=True)
    best_ckpt = os.path.join(args.out_dir, "student_resnet50_depth_best_2.pth")
    log_csv = os.path.join(args.out_dir, "student_resnet50_depth_losses_2.csv")
    with open(log_csv, "w") as f:
        f.write("epoch,train_l1,val_l1,time_s\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_l1 = run_epoch(
            model, train_loader, device, scaler, optim, sched, args.alpha, phase="train"
        )
        val_l1 = run_epoch(model, val_loader, device, None, None, None, args.alpha, phase="valid")
        t_s = time.time() - t0

        print(f"[{epoch:02d}/{args.epochs}] train L1 {tr_l1:.4f} val L1 {val_l1:.4f} ({t_s:.1f}s)")

        with open(log_csv, "a") as f:
            f.write(f"{epoch},{tr_l1:.4f},{val_l1:.4f},{t_s:.1f}\n")

        if val_l1 <= (stopper.best_score or float("inf")):
            torch.save(model.state_dict(), best_ckpt)
            print(f"  🔥 new best: {best_ckpt}")
        if stopper.step(val_l1):
            print("Early stopping.")
            break

    print("Done. Best model:", best_ckpt)


if __name__ == "__main__":
    main()
