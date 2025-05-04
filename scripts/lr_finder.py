#!/usr/bin/env python3
import argparse
import math
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets.kitti import KittiEigenDataset
from models.student_mobile_net_v3 import StudentMobileNetV3FeatKD  # swap in your model

@torch.no_grad()
def evaluate_batch(model, batch, device):
    model.eval()
    imgs  = batch['image'].to(device, non_blocking=True)
    imgs  = imgs.contiguous(memory_format=torch.channels_last)
    depth = batch['depth'].to(device, non_blocking=True)

    teacher_feats = batch.get('features')

    inp  = imgs  # or apply your calibration a*teachers + b
    raw_pred, s_feats = model(imgs, return_feats=True)
    raw_pred = F.interpolate(
        raw_pred, size=depth.shape[-2:], mode='bilinear', align_corners=False
    )  # shape (B,1,H,W)

    # normalize predictions and GT to [0,1]
    pred_norm  = raw_pred / 80.0
    depth_norm = depth    / 80.0

    # normalized L1 loss
    loss_depth = F.l1_loss(pred_norm, depth_norm)
    return loss_depth.item()



def find_lr(model, loader, device, 
            optimizer, start_lr, end_lr, num_steps):
    lrs = []
    losses = []

    # exponential scheduler
    mult = (end_lr / start_lr) ** (1/num_steps)
    lr = start_lr
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    it = iter(loader)
    for step in range(num_steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        model.train()
        optimizer.zero_grad()
        loss = evaluate_batch(model, batch, device)
        # tiny backward to get gradients
        loss_tensor = torch.tensor(loss, requires_grad=True, device=device)
        loss_tensor.backward()
        optimizer.step()

        lrs.append(lr)
        losses.append(loss)
        lr *= mult
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        if math.isnan(loss) or loss > 4 * losses[0]:
            break

    return lrs, losses

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_path",    required=True)
    p.add_argument("--split",        required=True)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--depth_h5_dir", type=str, default=None)
    p.add_argument("--feature_h5_dir", type=str, default=None)
    p.add_argument("--start_lr", type=float, default=1e-6)
    p.add_argument("--end_lr",   type=float, default=1.0)
    p.add_argument("--steps",    type=int,   default=100)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tfm = transforms.Compose([
        transforms.Resize((364,1242)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    # build a tiny loader
    ds = KittiEigenDataset(
        data_path=args.data_path,
        split=args.split,
        transform=tfm,
        depth_dir="dsadsa",
        feature_dir="dsadsa",
        depth_h5=args.depth_h5_dir,
        feature_h5=args.feature_h5_dir,
    )
    loader = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=4, pin_memory=True)

    # pick your model
    model = StudentMobileNetV3FeatKD().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.start_lr)

    lrs, losses = find_lr(model, loader, device,
                          optimizer,
                          args.start_lr, args.end_lr, args.steps)

    # plot
    plt.figure(figsize=(6,4))
    plt.plot(lrs, losses)
    plt.xscale('log')
    plt.xlabel("Learning Rate")
    plt.ylabel("Training Loss (L1)")
    plt.title("LR Finder")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.show()
