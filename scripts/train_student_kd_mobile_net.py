#!/usr/bin/env python
"""
Feature-map + Gram-KD for ResNet-50 student

Loss =  L1(depth)                         (output KD)
      + α * Σ MSE(feature maps)           (feature KD using multi-channel maps)
      + γ * Σ MSE(Gram matrices)           (relational KD using multi-channel maps)
"""

import os, time, argparse, warnings
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm.auto import tqdm

from datasets.kitti import KittiEigenDataset
from models.student_mobile_net_v3 import StudentMobileNetV3FeatKD
# mapping from ResNet stage → teacher feature indices
stage_to_idxs = {
    'layer1': [0, 1, 2],
    'layer2': [3, 4, 5, 6],
    'layer3': [7, 8, 9],
    'layer4': [10, 11, 12],
}

# ---------- Early stopping ---------- #
class EarlyStopping:
    def __init__(self, patience=5, min_delta=1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best_score, self.counter, self.should_stop = None, 0, False
    def step(self, metric: float):
        if self.best_score is None or metric < self.best_score - self.min_delta:
            self.best_score, self.counter = metric, 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop

# ---------- Gram matrix & normalization ---------- #
def l2_normalize(fmap: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    L2-normalise each channel map over spatial dims.
    fmap: (B, k, H, W)
    """
    norm = fmap.pow(2).sum(dim=(2,3), keepdim=True).sqrt().clamp_min(eps)
    return fmap / norm

# ---------- epoch loop ---------- #
def run_epoch(model, loader, device, scaler=None, optim=None, sched=None,
              alpha=0.1, gamma=0.05, phase="train"):
    """
    Single training/validation epoch with debug logging on the very first batch.
    - Normalizes L1 by 80, combines feature & gram losses, then rescales total loss by 80.
    - Prints raw_pred, normalized preds/GT, per-loss breakdown on epoch 1 batch 0.
    """
    is_train = optim is not None
    model.train(is_train)

    running_depth = 0.0
    total_samples = 0
    pbar = tqdm(loader, desc=phase, leave=False, dynamic_ncols=True)

    for batch_idx, batch in enumerate(pbar):
        # 1) Move data to GPU
        imgs  = batch['image'].to(device, non_blocking=True)
        imgs  = imgs.contiguous(memory_format=torch.channels_last)
        depth = batch['depth'].to(device, non_blocking=True)
        depth = depth.half() if scaler is not None else depth.float()
        teacher_feats = batch.get('features')

        # 2) Forward + compute normalized L1
        with torch.amp.autocast("cuda"):
            # raw model output in meters
            raw_pred, s_feats = model(imgs, return_feats=True)
            raw_pred = F.interpolate(
                raw_pred, size=depth.shape[-2:], mode='bilinear', align_corners=False
            )  # shape (B,1,H,W)

            # normalize predictions and GT to [0,1]
            pred_norm  = raw_pred / 80.0
            depth_norm = depth    / 80.0

            # normalized L1 loss
            loss_depth = F.l1_loss(pred_norm, depth_norm)

            # Debug prints on first batch of first epoch
            if phase == 'train' and batch_idx == 0:
                rp = raw_pred.detach()
                pn = pred_norm.detach()
                dn = depth_norm.detach()
                print(f"[DEBUG][{phase}] raw_pred:    min={rp.min():.3f}, max={rp.max():.3f}, mean={rp.mean():.3f}")
                print(f"[DEBUG][{phase}] pred_norm:   min={pn.min():.3f}, max={pn.max():.3f}, mean={pn.mean():.3f}")
                print(f"[DEBUG][{phase}] depth_norm:  min={dn.min():.3f}, max={dn.max():.3f}, mean={dn.mean():.3f}")
                print(f"[DEBUG][{phase}] loss_depth (norm): {loss_depth.item():.4f}")

        # 3) Feature & Gram losses (FP32)
        feat_loss     = 0.0
        gram_loss_val = 0.0
        if teacher_feats is not None:
            # move teacher features to GPU
            teacher_feats = {k: v.to(device).float() for k, v in teacher_feats.items()}
            for stage, idxs in stage_to_idxs.items():
                if stage not in s_feats:
                    continue
                s_map = s_feats[stage].float()  # (B, k, Hs, Ws)
                # stack & average teacher maps
                keys   = [f"layer_{i}" for i in idxs]
                t_stack= torch.stack([teacher_feats[k] for k in keys], dim=1)  # (B, k, Ht, Wt)
                t_mean = t_stack.mean(dim=1, keepdim=False)                   # (B, k, Ht, Wt)
                # resize to student spatial dims
                _, _, Hs, Ws = s_map.shape
                t_rs = F.interpolate(t_mean, size=(Hs, Ws), mode='bilinear', align_corners=False)
                # feature MSE
                feat_loss += F.mse_loss(s_map, t_rs)
                # L2 normalize and compute Gram
                s_norm = l2_normalize(s_map)
                t_norm = l2_normalize(t_rs)
                B, k, H, W = s_norm.shape
                N = H * W
                s_flat = s_norm.view(B, k, N)
                t_flat = t_norm.view(B, k, N)
                Gs = torch.bmm(s_flat, s_flat.transpose(1, 2)).div(N)
                Gt = torch.bmm(t_flat, t_flat.transpose(1, 2)).div(N)
                gram_loss_val += F.mse_loss(Gs, Gt)

        # 4) Combine & rescale total loss
        loss_norm = loss_depth + alpha * feat_loss + gamma * gram_loss_val
        loss      = loss_norm * 80.0

        # Debug feature/Gram breakdown on first batch
        if phase == 'train' and batch_idx == 0:
            print(f"[DEBUG][{phase}] feat_loss: {feat_loss:.4f}, gram_loss: {gram_loss_val:.4f}")
            print(f"[DEBUG][{phase}] total loss_norm: {loss_norm.item():.4f}, total loss (m): {loss.item():.4f}")

        # 5) Backward & step if training
        if is_train:
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            if sched is not None:
                sched.step()

        # 6) Track & display running L1 (normalized)
        bsz = imgs.size(0)
        running_depth += loss.item() * bsz
        total_samples += bsz
        pbar.set_postfix(depth_l1=running_depth / total_samples)

    return running_depth / total_samples

# ---------- main ---------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_path', required=True)
    ap.add_argument('--depth_dir', required=True)
    ap.add_argument('--feature_dir', required=True)
    ap.add_argument('--split', default='eigen_zhou')
    ap.add_argument('--out_dir', default='featkd_gram_ckpts')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--alpha', type=float, default=0.10)
    ap.add_argument('--gamma', type=float, default=0.01)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--val_frac', type=float, default=0.1)
    ap.add_argument('--num_workers', type=int, default=16)
    ap.add_argument('--depth_h5_dir', default=None)
    ap.add_argument('--feature_h5_dir', default=None)
    args = ap.parse_args()

    # transforms
    tfm = transforms.Compose([
        transforms.Resize((364,1242)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    # dataset
    full_ds = KittiEigenDataset(
        data_path=args.data_path,
        split=args.split,
        transform=tfm,
        depth_dir=args.depth_dir,
        feature_dir=args.feature_dir,
        depth_h5=args.depth_h5_dir,
        feature_h5=args.feature_h5_dir,
    )
    n_val = int(len(full_ds) * args.val_frac)
    train_ds, val_ds = random_split(full_ds, [len(full_ds)-n_val, n_val],
                                    generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, 
                              batch_size=args.batch_size, # Set by user
                              shuffle=True, 
                              num_workers=args.num_workers, # Set by user, typically 8
                              pin_memory=True,
                              persistent_workers=True,
                              prefetch_factor=2,
                              drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=4,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True,
                              persistent_workers=True,
                              prefetch_factor=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda': torch.backends.cudnn.benchmark = True

    # model: half+channels_last
    model = StudentMobileNetV3FeatKD(pretrained=True).to(device, memory_format=torch.channels_last)

    # ckpt_path = os.path.join("ckpts_student", "student_resnet50_best_gram.pth")
    # ckpt = torch.load(ckpt_path, map_location='cpu')
    # stripped = {k.replace("_orig_mod.", ""): v for k,v in ckpt.items()}
    # model.load_state_dict(stripped, strict=False)

    # model = model.half()
    try:
        model = torch.compile(model)
    except:
        pass

    optim = torch.optim.AdamW(model.parameters(), 
                              lr=args.lr, 
                              weight_decay=args.wd)
    steps_per_epoch = len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=args.lr, total_steps=args.epochs*steps_per_epoch,
        pct_start=0.1, anneal_strategy='cos')
    scaler = torch.GradScaler("cuda")
    stopper = EarlyStopping(patience=args.patience)

    os.makedirs(args.out_dir, exist_ok=True)
    best_ckpt = os.path.join(args.out_dir, 'student_resnet50_best_gram.pth')
    log_csv   = os.path.join(args.out_dir, 'loss_log_gram.csv')
    with open(log_csv, 'w') as f:
        f.write('epoch,train_l1,val_l1,time_s\n')

    for epoch in range(1, args.epochs+1):
        t0 = time.time()
        tr_l1 = run_epoch(model, train_loader, device,
                          scaler, optim, sched,
                          args.alpha, args.gamma, phase='train')
        vl_l1 = run_epoch(model, val_loader,   device,
                          None, None, None,
                          args.alpha, args.gamma, phase='valid')
        dt = time.time()-t0
        sched.step(vl_l1)

        print(f"[{epoch:02d}/{args.epochs}] train L1 {tr_l1:.4f}  val L1 {vl_l1:.4f} ({dt:.1f}s)")
        with open(log_csv,'a') as f:
            f.write(f"{epoch},{tr_l1:.4f},{vl_l1:.4f},{dt:.1f}\n")

        if vl_l1 < (stopper.best_score or float('inf')) - stopper.min_delta:
            torch.save(model.state_dict(), best_ckpt)
            print(f"  🔥 New best: {best_ckpt}")
        if stopper.step(vl_l1):
            print("Early stopping.")
            break

    print(f"Done. Best model: {best_ckpt}")

if __name__=='__main__':
    main()
