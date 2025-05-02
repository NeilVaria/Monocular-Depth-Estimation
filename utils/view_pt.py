#!/usr/bin/env python3
"""
View .pt depth or feature files.
Handles both single-channel (H, W) and multi-channel (D, H, W) features
by averaging multi-channel features for visualization.

Usage:
  # View a single depth/feature PT
  python view_pt.py --path /path/to/features_or_depth_pt/some_file.pt

  # View all PTs in a folder (one by one)
  python view_pt.py --dir /path/to/features_or_depth_dir
"""

import os
import argparse
import torch
import matplotlib.pyplot as plt
from pathlib import Path
import warnings

def show_depth_tensor(tensor, title="Depth"):
    """
    Visualize a depth tensor (1, H, W) or (H, W).
    """
    if not isinstance(tensor, torch.Tensor):
         print(f"Error: Expected a Tensor for depth, got {type(tensor)}")
         return
         
    # Ensure tensor is on CPU and float for processing/clipping
    arr = tensor.squeeze().cpu().float().numpy() 
    print(f"{title} - Shape: {arr.shape}, Min: {arr.min():.4f}, Max: {arr.max():.4f}")
    
    # Clamp to [0, 80] for consistent depth visualization
    arr = arr.clip(0, 80) 
    
    plt.figure(figsize=(8, 6)) # Adjusted figure size slightly
    plt.imshow(arr, cmap="plasma")
    plt.colorbar(label="Depth (m)")
    plt.title(title)
    plt.axis("off")
    plt.show()

def show_feature_dict(feats, title="Features"):
    """
    Visualize features from a dictionary.
    If features are multi-channel (D, H, W), they are averaged across D.
    If features are single-channel (H, W), they are shown directly.
    """
    if not isinstance(feats, dict):
        print(f"Error: Expected a dictionary for features, got {type(feats)}")
        return
        
    # Filter out non-tensor items just in case
    keys = sorted([k for k, v in feats.items() if isinstance(v, torch.Tensor)])
    n = len(keys)
    if n == 0:
        print("No valid tensor features found in the dictionary.")
        return
        
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*3.5)) # Adjusted figsize
    # Ensure axes is always an array, even if rows*cols=1
    axes = axes.flatten() if n > 1 else [axes] 
    
    print(f"\n--- Features: {title} ---")
    for i, k in enumerate(keys):
        tensor = feats[k].cpu().float() # Ensure CPU and float
        
        if tensor.ndim == 3: # Assume (D, H, W)
            D, H, W = tensor.shape
            print(f"  {k}: Shape={tensor.shape} -> Averaging over D={D} channels.")
            # Average across channel dimension (D)
            arr_2d = tensor.mean(dim=0).numpy() 
        elif tensor.ndim == 2: # Assume (H, W) - already averaged
            H, W = tensor.shape
            print(f"  {k}: Shape={tensor.shape} (Already 2D)")
            arr_2d = tensor.numpy()
        else:
            print(f"  {k}: Skipping - Unsupported shape {tensor.shape}")
            axes[i].axis("off") # Hide axis for skipped items
            continue

        # Get min/max for colorbar scaling (more informative than imshow default)
        vmin = arr_2d.min()
        vmax = arr_2d.max()
        print(f"    -> Displaying {H}x{W} map. Min={vmin:.4f}, Max={vmax:.4f}")
        
        ax = axes[i]
        # Use specific vmin/vmax for potentially better color contrast
        im = ax.imshow(arr_2d, cmap="viridis", vmin=vmin, vmax=vmax) 
        ax.set_title(k)
        ax.axis("off")
        # Add colorbar to each subplot
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04) 

    # Hide any unused subplots
    for j in range(n, len(axes)):
        axes[j].axis("off")
        
    plt.suptitle(title, fontsize=14) # Add main title
    plt.tight_layout(rect=[0, 0.03, 1, 0.97]) # Adjust layout to prevent title overlap
    plt.show()

def view_file(path):
    """Loads a .pt file and calls the appropriate viewing function."""
    try:
        # Load data onto CPU directly
        data = torch.load(path, map_location="cpu") 
        basename = Path(path).name
        
        if isinstance(data, dict):
            show_feature_dict(data, title=basename)
        elif isinstance(data, torch.Tensor):
             show_depth_tensor(data, title=basename)
        else:
             print(f"Error: Loaded data is not a dict or tensor (type: {type(data)})")
             
    except Exception as e:
        print(f"Error loading or processing file {path}: {e}")

def main():
    p = argparse.ArgumentParser(description="View .pt depth or feature files")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--path", type=str,
                     help="Path to a single .pt file (depth or feature dict)")
    grp.add_argument("--dir",  type=str,
                     help="Directory containing .pt files to view (one by one)")
    args = p.parse_args()

    # Filter matplotlib warnings for cleaner output if needed
    # warnings.filterwarnings("ignore", category=UserWarning, module='matplotlib')

    if args.path:
        path_obj = Path(args.path)
        if not path_obj.is_file():
            print(f"Error: File not found at {args.path}")
            return
        if path_obj.suffix != ".pt":
             print(f"Warning: File {args.path} does not have a .pt extension.")
             
        print(f"Viewing single file: {path_obj}")
        view_file(str(path_obj))
        
    else: # args.dir
        dir_path = Path(args.dir)
        if not dir_path.is_dir():
            print(f"Error: Directory not found at {args.dir}")
            return
            
        # Find .pt files directly within the specified directory (not recursive)
        # files = sorted(dir_path.glob("*.pt")) 
        # OR find recursively:
        files = sorted(dir_path.rglob("*.pt")) # Use rglob for recursive search

        if not files:
            print(f"No .pt files found recursively under {args.dir}")
            return
            
        print(f"Found {len(files)} .pt files in {args.dir} (recursive).")
        for f in files:
            print(f"\n== Viewing {f} ==")
            view_file(str(f))
            try:
                 # Add a prompt to continue, handle Ctrl+C
                 input("Press Enter to view next file (or Ctrl+C to exit)...") 
            except KeyboardInterrupt:
                 print("\nExiting.")
                 break

if __name__ == "__main__":
    main()