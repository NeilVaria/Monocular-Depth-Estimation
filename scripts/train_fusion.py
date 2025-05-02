#!/usr/bin/env python3
"""
Training script for FusionNet with early stopping, mixed precision,
checkpointing, performance optimizations, progress bars, and CSV logging
Supports arbitrary number of teachers (e.g. 2)
"""
import argparse
import os
import time
import csv
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim import Adam
from tqdm import tqdm
from datasets.kitti_ensemble_pt import KittiEnsembleDataset
from models.fusionNet import MixtureOfExpertsFusionNet as FusionNet
from torch.nn.utils import clip_grad_norm_
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32   = True


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True

    # Load dataset
    ds = KittiEnsembleDataset(
        data_path    = args.data_path,
        split        = args.split,
        teacher_dirs = args.teacher_dirs,
        transform    = None
    )
    num_t = len(args.teacher_dirs)

    total = len(ds)
    val_count = int(args.val_split * total)
    train_count = total - val_count
    train_ds, val_ds = random_split(ds, [train_count, val_count])

    train_loader = DataLoader(
        train_ds, batch_size=args.bs, shuffle=True,
        num_workers=args.workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.bs, shuffle=False,
        num_workers=args.workers, pin_memory=True
    )

    # CSV logging
    os.makedirs(os.path.dirname(args.csv_out) or '.', exist_ok=True)
    csv_file = open(args.csv_out, mode='w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['epoch', 'train_l1', 'val_l1', 'time_s'])

    # Model, optimizer, scaler, scheduler
    model = FusionNet(in_channels=num_t).to(device)
    model = model.to(memory_format=torch.channels_last)

    # compile model for faster training
    if torch.cuda.is_available():
        model = torch.compile(model, mode="default", dynamic=True)
    else:
        print("Warning: CUDA not available, skipping torch.compile()")


    optimizer = Adam(model.parameters(), lr=args.lr)
    scaler = torch.GradScaler("cuda")
    scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

    

    # Load calibration for N teachers
    ck = torch.load(args.calib)
    a = ck['a'].view(1, num_t, 1, 1).to(device)
    b = ck['b'].view(1, num_t, 1, 1).to(device)

    best_val_loss = float('inf')
    epochs_no_improve = 0

    for epoch in range(1, args.epochs+1):
        start_time = time.time()
        model.train()
        train_l1_sum = 0.0
        train_loss_sum = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch:02d} [Train]", leave=False)

        for batch in train_bar:
            teachers = batch['teachers'].to(device, non_blocking=True)
            gt       = batch['gt'].to(device, non_blocking=True)
            mask     = batch['mask'].to(device, non_blocking=True).bool()

            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                inp = a * teachers + b            # calibrated depth maps
                inp = inp.to(memory_format=torch.channels_last)
                pred = model(inp, inp).clamp(min=1e-3, max=80.0)
                pred = pred.squeeze(1)           # (B,H,W)
                pred = torch.nan_to_num(pred, nan=1e-3, posinf=80.0, neginf=1e-3)

                pred_masked = pred[mask]
                gt_masked   = gt[mask].clamp(min=1e-3)

                l1 = F.l1_loss(pred_masked, gt_masked)
                d  = torch.log(pred_masked) - torch.log(gt_masked)
                si = (d**2).mean() - (d.sum()**2) / (d.numel()**2)
                dx = torch.abs(pred[:,:,1:] - pred[:,:,:-1]).mean()
                dy = torch.abs(pred[:,1:,:] - pred[:,:-1,:]).mean()
                sm = dx + dy
                loss = l1 + args.lambda_si * si + args.lambda_sm * sm

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            train_l1_sum += l1.item()
            train_loss_sum += loss.item()
            n = train_bar.n + 1
            train_bar.set_postfix(l1=f"{train_l1_sum/n:.4f}", loss=f"{train_loss_sum/n:.4f}")

        train_l1 = train_l1_sum / len(train_loader)

        # Validation
        model.eval()
        val_l1_sum = 0.0
        val_loss_sum = 0.0
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch:02d} [Val]", leave=False)

        with torch.no_grad():
            for batch in val_bar:
                teachers = batch['teachers'].to(device, non_blocking=True)
                gt       = batch['gt'].to(device, non_blocking=True)
                mask     = batch['mask'].to(device, non_blocking=True).bool()

                with torch.amp.autocast("cuda"):
                    inp = a * teachers + b
                    inp = inp.to(memory_format=torch.channels_last)
                    pred = model(inp, inp).clamp(min=1e-3, max=80.0)
                    pred = pred.squeeze(1)
                    pred = torch.nan_to_num(pred, nan=1e-3, posinf=80.0, neginf=1e-3)

                    pred_masked = pred[mask]
                    gt_masked   = gt[mask].clamp(min=1e-3)

                    l1 = F.l1_loss(pred_masked, gt_masked)
                    d  = torch.log(pred_masked) - torch.log(gt_masked)
                    si = (d**2).mean() - (d.sum()**2) / (d.numel()**2)
                    dx = torch.abs(pred[:,:,1:] - pred[:,:,:-1]).mean()
                    dy = torch.abs(pred[:,1:,:] - pred[:,:-1,:]).mean()
                    sm = dx + dy
                    loss = l1 + args.lambda_si * si + args.lambda_sm * sm

                val_l1_sum += l1.item()
                val_loss_sum += loss.item()
                n = val_bar.n + 1
                val_bar.set_postfix(l1=f"{val_l1_sum/n:.4f}", loss=f"{val_loss_sum/n:.4f}")

        val_l1 = val_l1_sum / len(val_loader)
        scheduler.step(val_l1)

        elapsed = time.time() - start_time
        print(f"Epoch {epoch:02d} | Train L1: {train_l1:.4f} | Val L1: {val_l1:.4f} | Time: {elapsed:.1f}s")

        csv_writer.writerow([epoch, f"{train_l1:.6f}", f"{val_l1:.6f}", f"{elapsed:.2f}"])
        csv_file.flush()

        if val_l1 + args.min_delta < best_val_loss:
            best_val_loss = val_l1
            epochs_no_improve = 0
            torch.save(model.state_dict(), args.ckpt)
            print(f"  Improved. Saved best model to {args.ckpt}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping after {epoch} epochs without improvement.")
                break

    csv_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FusionNet with progress bars and CSV logging")
    parser.add_argument("--data_path",    required=True)
    parser.add_argument("--split",        required=True)
    parser.add_argument("--teacher_dirs", nargs=2, required=True,
                        help="Two directories with teacher outputs")
    parser.add_argument("--calib",        required=True)
    parser.add_argument("--ckpt",         default="fusion_best.ckpt")
    parser.add_argument("--csv_out",      default="train_log.csv",
                        help="CSV output path for loss log")
    parser.add_argument("--bs",   type=int,   default=32)
    parser.add_argument("--lr",   type=float, default=2e-4)
    parser.add_argument("--epochs",type=int,   default=50)
    parser.add_argument("--workers",type=int,  default=8)
    parser.add_argument("--lambda_si", type=float, default=0.5)
    parser.add_argument("--lambda_sm", type=float, default=0.1)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    args = parser.parse_args()
    train(args)
