#!/usr/bin/env python3
"""
View .pt depth or feature files.

Usage:
  # View a single depth PT
  python view_pt.py --path /path/to/depth_pt/0000000001.pt

  # View all PTs in a folder (one by one)
  python view_pt.py --dir /path/to/depth_pt
"""

import os
import argparse
import torch
import matplotlib.pyplot as plt
from pathlib import Path

def show_depth_tensor(tensor, title="Depth"):
    """
    tensor: torch.Tensor of shape (1, H, W) or (H, W)
    """
    arr = tensor.squeeze().cpu().numpy()
    plt.figure(figsize=(6, 6))
    plt.imshow(arr, cmap="plasma")
    plt.colorbar(label="Depth (m)")
    plt.title(title)
    plt.axis("off")
    plt.show()

def show_feature_dict(feats, title="Features"):
    """
    feats: dict of { layer_name: Tensor(H, W) }
    """
    keys = sorted(feats.keys())
    n = len(keys)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*4))
    axes = axes.flatten()
    for i, k in enumerate(keys):
        arr = feats[k].cpu().numpy()
        print(f"{k}: {arr.shape}")
        
        ax = axes[i]
        im = ax.imshow(arr, cmap="viridis")
        ax.set_title(k)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    # hide extras
    for j in range(i+1, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.show()

def view_file(path):
    data = torch.load(path, map_location="cpu")
    basename = Path(path).name
    if isinstance(data, dict):
        show_feature_dict(data, title=basename)
    else:
        show_depth_tensor(data, title=basename)

def main():
    p = argparse.ArgumentParser(description="View .pt depth or feature files")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--path", type=str,
                     help="Path to a single .pt file")
    grp.add_argument("--dir",  type=str,
                     help="Directory containing .pt files to view (one by one)")
    args = p.parse_args()

    if args.path:
        if not os.path.isfile(args.path):
            print(f"Error: {args.path} not found")
            return
        view_file(args.path)
    else:
        # gather all .pt under dir (non‐recursive)
        files = sorted(Path(args.dir).rglob("*.pt"))
        if not files:
            print(f"No .pt files found in {args.dir}")
            return
        for f in files:
            print(f"\n== Viewing {f} ==")
            view_file(str(f))
            input("Press Enter to continue...")

if __name__ == "__main__":
    main()
