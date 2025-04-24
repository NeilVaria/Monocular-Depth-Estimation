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
from models.student import StudentResNet50Depth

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
    # sample hyperparameters
    lr           = trial.suggest_float('lr',            1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float('weight_decay',  1e-6, 1e-3, log=True)
    # alpha        = trial.suggest_float('alpha',         0.1,  0.9)

    model     = StudentResNet50Depth().to(device)
    model = torch.compile(model, backend="inductor")
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # light training (5 epochs)
    model.train()
    for _ in range(3):
        loop = tqdm(train_loader,
            desc=f"Trial {trial.number} train",
            leave=False)
        for batch in loop:
            imgs = batch['image'].to(device, non_blocking=True)
            td   = batch['depth'].to(device, non_blocking=True)
            preds = model(imgs)

            # ensure shape [B,1,H,W]
            teacher = td if td.dim()==4 else td.unsqueeze(1)
            kd_loss   = F.l1_loss(preds, teacher)
            # task_loss = kd_loss     # same here
            loss = kd_loss 
            # loss = alpha * kd_loss + (1-alpha) * task_loss
            loop.set_postfix(loss=f"{loss.item():.4f}")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # validation
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for batch in val_loader:
            imgs = batch['image'].to(device, non_blocking=True)
            td   = batch['depth'].to(device, non_blocking=True)
            preds = model(imgs)

            teacher = td if td.dim()==4 else td.unsqueeze(1)
            loss = F.l1_loss(preds, teacher)
            total_loss += loss.item() * imgs.size(0)
            count += imgs.size(0)
    
    print(f"Trial {trial.number} completed with loss: {total_loss / count}")

    return total_loss / count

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

    # create study
    study = optuna.create_study(direction='minimize')

    # optimize
    study.optimize(lambda t: objective(t, train_loader, val_loader, device),
                   n_trials=args.n_trials, show_progress_bar=True)

    # save best params
    best = study.best_params
    with open(f'{args.study_name}_best_params.json', 'w') as f:
        json.dump(best, f, indent=2)

    # export trials for later viz
    df = study.trials_dataframe()
    df.to_csv(f'{args.study_name}_trials.csv', index=False)

    # try to export Optuna HTML plots
    try:
        from optuna.visualization import plot_optimization_history, plot_param_importances
        plot_optimization_history(study).write_html(f'{args.study_name}_history.html')
        plot_param_importances(study).write_html(f'{args.study_name}_importances.html')
    except ImportError:
        print("Plotly not installed—skipping HTML plots.")

    print("Best params saved to", f'{args.study_name}_best_params.json')
    print("Trial logs to", f'{args.study_name}_trials.csv')

if __name__ == '__main__':
    main()
