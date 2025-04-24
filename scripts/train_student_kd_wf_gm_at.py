#!/usr/bin/env python
"""
Feature-map + Attention-Transfer + Gram-KD for ResNet-50 student

Loss =  L1(depth)                         (output KD)
      + α · Σ  MSE( feature avg )         (feature KD)
      + β · Σ  MSE( attention maps )      (AT KD)
      + γ · Σ  MSE( Gram matrices )       (relational KD)
"""

import os, time, argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm.auto import tqdm

from datasets.kitti import KittiEigenDataset
from models.student_wf import StudentResNet50FeatKD

# ---------- layer index buckets (unchanged) ---------- #
stage_to_idxs = {
    'layer1': [0, 1, 2],
    'layer2': [3, 4, 5, 6],
    'layer3': [7, 8, 9],
    'layer4': [10,11,12],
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
            if self.counter >= self.patience: self.should_stop = True
        return self.should_stop

# ---------- helpers for new losses ---------- #
def attention_map(t: torch.Tensor) -> torch.Tensor:
    """Channel-wise energy ‖x‖₂ and ℓ₂ normalisation → (B,1,H,W)."""
    a = (t**2).sum(dim=1, keepdim=True)                   # (B,1,H,W)
    norm = a.flatten(1).norm(p=2, dim=1, keepdim=True) + 1e-6
    return a / norm.view(-1, 1, 1, 1)

def gram_loss(s_map: torch.Tensor, t_map: torch.Tensor) -> torch.Tensor:
    """Gram-matrix MSE for (B,1,H,W) maps averaged over batch."""
    B, _, H, W = s_map.shape
    N = H * W
    s_flat = s_map.view(B, N)
    t_flat = t_map.view(B, N)
    Gs = (s_flat @ s_flat.T) / N         # (B,B)
    Gt = (t_flat @ t_flat.T) / N
    return F.mse_loss(Gs, Gt)

# ---------- epoch loop ---------- #
def run_epoch(model, loader, device, scaler=None, optim=None,
              alpha=0.1, beta=0.02, gamma=0.05, phase="train"):

    is_train = optim is not None
    model.train(is_train)
    running, total = 0.0, 0
    pbar = tqdm(loader, desc=phase, leave=False, dynamic_ncols=True)

    for batch in pbar:
        img   = batch['image'].to(device, non_blocking=True)
        depth = batch['depth'].to(device, non_blocking=True)      # (B,1,364,1242)
        feats = batch.get('features')                             # dict of (B,H,W)

        if not is_train:
            torch.set_grad_enabled(False)

        with torch.amp.autocast("cuda"):
            pred, s_feats = model(img, return_feats=True)         # student fwd
            pred = F.interpolate(pred, size=depth.shape[-2:], mode='bilinear', align_corners=False)
            loss_depth = F.l1_loss(pred, depth)

            loss_feat = loss_at = loss_gram = 0.0
            if feats is not None:
                for stage, idxs in stage_to_idxs.items():
                    keys   = [f"layer_{i}" for i in idxs]
                    t_maps = torch.stack([feats[k] for k in keys], dim=1).to(device)  # (B,len, Ht,Wt)
                    t_mean = t_maps.mean(1, keepdim=True)                             # (B,1,Ht,Wt)

                    s_map  = s_feats[stage].mean(1, keepdim=True)                     # (B,1,Hs,Ws)
                    t_rs   = F.interpolate(t_mean, size=s_map.shape[-2:], mode='bilinear',
                                           align_corners=False)

                    # -------- feature MSE --------
                    loss_feat += F.mse_loss(s_map, t_rs)

                    # -------- Attention-Transfer --------
                    # 1. student attention   (B,1,Hs,Ws)
                    A_s = attention_map(s_feats[stage])

                    # 2. teacher attention raw (B,1,Ht,Wt)
                    A_t = attention_map(t_maps)

                    # 3. resize teacher → student spatial dims
                    A_t = F.interpolate(A_t, size=A_s.shape[-2:], mode='bilinear',
                                        align_corners=False)

                    # 4. AT loss
                    loss_at += F.mse_loss(A_s, A_t)

                    # -------- Gram KD --------
                    loss_gram += gram_loss(s_map, t_rs)

            loss = loss_depth + alpha*loss_feat + beta*loss_at + gamma*loss_gram

        if is_train:
            scaler.scale(loss).backward()
            scaler.step(optim); scaler.update()
            optim.zero_grad(set_to_none=True)

        running += loss_depth.item() * img.size(0)
        total   += img.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

        if not is_train: torch.set_grad_enabled(True)

    return running / total

# ---------- main ---------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_path', required=True)
    ap.add_argument('--depth_dir', required=True)
    ap.add_argument('--split', default='eigen_zhou')
    ap.add_argument('--out_dir', default='featkd_ckpts')
    ap.add_argument('--epochs',  type=int, default=40)
    ap.add_argument('--batch_size', type=int, default=6)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--alpha', type=float, default=0.10)   # feature MSE weight
    ap.add_argument('--beta',  type=float, default=0.02)   # AT weight 🔹
    ap.add_argument('--gamma', type=float, default=0.05)   # Gram weight 🔹
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--val_frac', type=float, default=0.1)
    args = ap.parse_args()

    tfm = transforms.Compose([
        transforms.Resize((364,1242)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    full_ds = KittiEigenDataset(
        data_path=args.data_path, split=args.split,
        transform=tfm,
        depth_dir=args.depth_dir, feature_dir=args.depth_dir
    )
    n_val = int(len(full_ds)*args.val_frac)
    train_ds, val_ds = random_split(full_ds, [len(full_ds)-n_val, n_val],
                                    generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=12,
                              pin_memory=True, persistent_workers=True,
                              prefetch_factor=4)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=8,
                              pin_memory=True, persistent_workers=True,
                              prefetch_factor=4)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda': torch.backends.cudnn.benchmark = True

    model  = StudentResNet50FeatKD().to(device)
    model  = torch.compile(model, backend="inductor")
    optim  = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optim, factor=0.5, patience=2, verbose=True, min_lr=1e-6)
    scaler = torch.GradScaler("cuda")
    stopper= EarlyStopping(patience=args.patience)

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_best = os.path.join(args.out_dir, 'student_resnet50_best_at_gram.pth')
    log_csv   = os.path.join(args.out_dir, 'loss_log_at_gram.csv')
    with open(log_csv,'w') as f: f.write("epoch,train_l1,val_l1,time_s\n")

    for epoch in range(1, args.epochs+1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, device,
                       scaler, optim,
                       args.alpha, args.beta, args.gamma, phase="train")
        vl = run_epoch(model, val_loader, device,
                       None,  None,
                       args.alpha, args.beta, args.gamma, phase="valid")
        secs = time.time()-t0
        sched.step(vl)

        print(f"[{epoch:02d}/{args.epochs}] train L1 {tr:.4f}  val L1 {vl:.4f} ({secs:.1f}s)")
        with open(log_csv,'a') as f:
            f.write(f"{epoch},{tr:.4f},{vl:.4f},{secs:.1f}\n")

        if vl <= (stopper.best_score or float('inf')):
            torch.save(model.state_dict(), ckpt_best)
            print(f"  🔥 new best: {ckpt_best}")
        if stopper.step(vl):
            print("Early stopping."); break

    print("Done. Best model:", ckpt_best)

if __name__ == "__main__":
    main()
