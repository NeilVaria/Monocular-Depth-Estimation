# hyperparam_tuning.py
import os
import json
import argparse

import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm.auto import tqdm

from datasets.kitti import KittiEigenDataset
from models.student_wf import StudentResNet50FeatKD

stage_to_idxs = {
    'layer1': [0,1,2],
    'layer2': [3,4,5,6],
    'layer3': [7,8,9],
    'layer4': [10,11,12],
}

def get_data_loaders(data_path, depth_dir, feature_dir, split, subset_frac, val_frac, batch_size):
    # basic transform (no augmentations, we just need speed for tuning)
    tfm = transforms.Compose([
        transforms.Resize((364, 1242)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std=[0.229,0.224,0.225]),
    ])

    # load the full dataset
    full_set = KittiEigenDataset(
        data_path   = data_path,
        split       = split,
        transform   = tfm,
        depth_dir   = depth_dir,
        feature_dir = feature_dir,
    )

    # carve out subset_frac (e.g. 0.1 for 10%) 
    total = len(full_set)
    subset_size = max(1, int(total * subset_frac))
    rest_size   = total - subset_size
    _, subset = random_split(full_set, [rest_size, subset_size],
                             generator=torch.Generator().manual_seed(123))

    # within that subset, split into train/val
    val_size   = max(1, int(subset_size * val_frac))
    train_size = subset_size - val_size
    train_ds, val_ds = random_split(subset, [train_size, val_size],
                                    generator=torch.Generator().manual_seed(456))

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=8, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )
    return train_loader, val_loader

def objective(trial, train_loader, val_loader, device):
    # 1) sample hyperparameters
    lr           = trial.suggest_float('lr',           1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    alpha        = trial.suggest_float('alpha',        0.0,  1.0)
    gamma        = trial.suggest_float('gamma',        0.0,  1.0)

    # 2) build model & optimizer
    model     = StudentResNet50FeatKD(pretrained=True).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # 3) quick tuning: 3 training epochs
    for _ in range(3):
        _ = run_epoch(model, train_loader, device, optimizer, alpha, gamma, phase="train")

    # 4) validation pass (no optimizer)
    val_l1 = run_epoch(model, val_loader, device, None, alpha, gamma, phase="valid")
    print(f"Trial {trial.number}: lr={lr:.1e}, wd={weight_decay:.1e}, "
          f"alpha={alpha:.2f}, gamma={gamma:.2f} → val_l1={val_l1:.4f}")
    return val_l1


def run_epoch(model, loader, device, optimizer, alpha, gamma, phase="train"):
    """
    Runs one epoch. If optimizer is not None, does a training pass;
    otherwise validation.  
    Now uses both feature-MSE (weight alpha) and Gram-KD (weight gamma).
    """
    is_train = optimizer is not None
    model.train(is_train)

    running_depth = 0.0
    count = 0
    loop = tqdm(loader, desc=f"{phase}", leave=False)

    for batch in loop:
        imgs   = batch['image'].to(device)
        depths = batch['depth'].to(device)  # (B,1,H,W)
        feats  = batch.get('features')      # dict of (B,H_t,W_t)

        with torch.amp.autocast(device_type="cuda"):
            pred, s_feats = model(imgs, return_feats=True)
            pred = F.interpolate(pred, size=depths.shape[-2:], 
                                 mode='bilinear', align_corners=False)

            # 1) depth‐L1
            loss_depth = F.l1_loss(pred, depths)

            # 2) feature‐MSE KD
            loss_feat = 0.0
            if feats is not None:
                for stage, idxs in stage_to_idxs.items():
                    # stack teacher feature maps
                    t_maps   = torch.stack([feats[f"layer_{i}"] for i in idxs], dim=1).to(device)
                    t_bucket = t_maps.mean(1, keepdim=True)
                    s_map    = s_feats[stage].mean(1, keepdim=True)
                    t_rs     = F.interpolate(t_bucket, size=s_map.shape[-2:], 
                                             mode='bilinear', align_corners=False)
                    loss_feat += F.mse_loss(s_map, t_rs)

            # 3) Gram‐matrix KD
            loss_gram = 0.0
            if feats is not None:
                for stage, idxs in stage_to_idxs.items():
                    t_maps   = torch.stack([feats[f"layer_{i}"] for i in idxs], dim=1).to(device)
                    t_bucket = t_maps.mean(1, keepdim=True)
                    s_map    = s_feats[stage].mean(1, keepdim=True)
                    t_rs     = F.interpolate(t_bucket, size=s_map.shape[-2:], 
                                             mode='bilinear', align_corners=False)
                    # reshape to (B, N)
                    B, _, H, W = s_map.shape
                    N = H * W
                    s_flat = s_map.view(B, N)
                    t_flat = t_rs.view(B, N)
                    Gs = (s_flat @ s_flat.T) / N
                    Gt = (t_flat @ t_flat.T) / N
                    loss_gram += F.mse_loss(Gs, Gt)

            # total loss
            loss = loss_depth + alpha * loss_feat + gamma * loss_gram

        if is_train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        running_depth += loss_depth.item() * imgs.size(0)
        count         += imgs.size(0)
        loop.set_postfix(depth_l1=running_depth/count, total_loss=loss.item())

    return running_depth / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path',   type=str, required=True)
    parser.add_argument('--depth_dir',   type=str, required=True)
    parser.add_argument('--feature_dir', type=str, default=None)
    parser.add_argument('--split',       type=str, default='eigen_zhou')
    parser.add_argument('--subset_frac', type=float, default=0.1,
                        help='Fraction of full dataset to use for tuning')
    parser.add_argument('--val_frac',    type=float, default=0.2,
                        help='Validation fraction within the subset')
    parser.add_argument('--batch_size',  type=int, default=8)
    parser.add_argument('--n_trials',    type=int, default=40)
    parser.add_argument('--study_name',  type=str, default='kd_subset_study')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader = get_data_loaders(
        args.data_path, args.depth_dir, args.feature_dir,
        args.split, args.subset_frac, args.val_frac, args.batch_size
    )

    study = optuna.create_study(direction='minimize')
    study.optimize(
        lambda t: objective(t, train_loader, val_loader, device),
        n_trials=args.n_trials,
        show_progress_bar=True
    )

    # save results
    with open(f'{args.study_name}_best_params.json','w') as f:
        json.dump(study.best_params, f, indent=2)
    df = study.trials_dataframe()
    df.to_csv(f'{args.study_name}_trials.csv', index=False)

    

if __name__ == '__main__':
    main()