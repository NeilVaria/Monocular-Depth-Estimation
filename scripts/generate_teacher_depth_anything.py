#!/usr/bin/env python
"""
generate_teacher_depth_anything.py
Create DepthAnythingV2 pseudo-depth tensors and REDUCED feature maps 
using channel reduction inside the DepthAnythingV2 class.
"""
import os
import sys
import argparse
# import time # Removed
import logging
# from statistics import mean # Removed

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from PIL import Image

# Add the root directory of the project to the Python path
# Adjust this path if your directory structure is different
script_dir = os.path.dirname(__file__) if "__file__" in locals() else "." 
project_root = os.path.join(script_dir, '..')
if os.path.abspath(project_root) not in sys.path:
     if os.path.isdir(project_root):
         sys.path.append(os.path.abspath(project_root))
         print(f"Added {os.path.abspath(project_root)} to sys.path")
     else:
         print(f"Warning: Project root '{project_root}' not found relative to script '{script_dir}'. Imports might fail.")

# Import your dataset loader and model class
try:
    from datasets.kitti import KittiEigenDataset
    from models.depth_anything import DepthAnythingV2 # Import the updated class
except ImportError as e:
     print(f"Error importing modules. Make sure paths are correct and dependencies are installed: {e}")
     sys.exit(1)


# ---------------------- Logging Setup (Keep or simplify) ----------------------
LOG_FILE = "generate_teacher_depth_anything_reducedfeat_cls.log" # New log file name
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE),
    ],
)
logger = logging.getLogger(__name__)
# ---------------------------------------------------------------------

def identity(img):
    return img

def collate_pil(batch):
    return {
        "image":    [d["image"]    for d in batch],
        "filename": [d["filename"] for d in batch], 
    }

def make_depth_path(base_out_dir, rel_fname):
    base = os.path.splitext(rel_fname)[0]
    return os.path.join(base_out_dir, "depth", base + ".pt")

def make_feat_path(base_out_dir, rel_fname):
    base = os.path.splitext(rel_fname)[0]
    return os.path.join(base_out_dir, "features", base + ".pt")

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Generate teacher depth & reduced features using DepthAnythingV2 class."
    )
    parser.add_argument("--data_path",   required=True,
                        help="Path to the base KITTI dataset directory.")
    parser.add_argument("--output_dir",  required=True,
                        help="Directory where depth/ and features/ subdirs will be created.")
    parser.add_argument("--model_name",  default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
                        help="HuggingFace model identifier for DepthAnythingV2.")                
    parser.add_argument("--batch_size",  type=int, default=4) 
    parser.add_argument("--split",       default="eigen_zhou",
                        choices=["eigen_zhou", "eigen_full"])
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--target_channels", type=int, default=8, # Keep target channels arg
                        help="Target number of channels for features (0 or None to disable reduction).") 
    args = parser.parse_args()

    # Handle target_channels=0 meaning no reduction
    target_channels_arg = args.target_channels if args.target_channels > 0 else None

    # --- Dataset & Loader ---
    dataset = KittiEigenDataset(
        data_path=args.data_path,
        split=args.split,
        transform=identity, 
        depth_dir=None,    
        feature_dir=None,   
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True, 
        collate_fn=collate_pil,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    # --- Model ---
    logger.info(f"Loading DepthAnythingV2 teacher model: {args.model_name}")
    # Class __init__ handles setup (device, half, compile, etc.)
    teacher = DepthAnythingV2(model_name=args.model_name, debug=False) 
    logger.info(f"Teacher model loaded on {teacher.device}")

    # --- Output Setup ---
    features_output_dir = os.path.join(args.output_dir, "features")
    logger.info(f"Outputting depth to: {os.path.join(args.output_dir, 'depth')}")
    if target_channels_arg:
        logger.info(f"Outputting REDUCED ({target_channels_arg}-ch) features to: {features_output_dir}")
    else:
         logger.info(f"Outputting FULL features to: {features_output_dir}")
         
    pbar = tqdm(total=len(dataset), desc=f"Generating {args.split}", unit="img")

    # --- Main Loop (No Timing) ---
    for batch in loader:
        images = batch["image"]    
        filenames = batch["filename"] 

        # ---- Call teacher method ----
        # Pass target_channels argument here
        res = teacher.predict_depth_batch(
            images, 
            return_features=True, 
            target_channels=target_channels_arg # Pass None or integer
        )
        
        depth_batch_cpu_half  = res.get("depth") # Should be on CPU, half precision
        # Features should also be on CPU, half precision, and potentially reduced channels
        reduced_features_cpu_half = res.get("features") 

        # ---- save to disk ----
        if depth_batch_cpu_half is None:
             logger.warning(f"Skipping batch starting with {filenames[0]} - No depth returned.")
             pbar.update(len(images))
             continue # Skip if essential output missing

        batch_size_processed = depth_batch_cpu_half.shape[0]

        for b in range(batch_size_processed):
             # Check bounds just in case batch processing had issues
             if b >= len(filenames): break 
             rel_fname = filenames[b]
             
             # --- Depth ---
             dpath = make_depth_path(args.output_dir, rel_fname)
             os.makedirs(os.path.dirname(dpath), exist_ok=True)
             torch.save(depth_batch_cpu_half[b], dpath) # Already CPU, half

             # --- Reduced/Full Features ---
             if reduced_features_cpu_half: # Only save if features exist
                 feat_dict = {}
                 for i in range(len(reduced_features_cpu_half)):
                     # reduced_features_cpu_half[i] is shape (B, k, Hf, Wf), float16, CPU
                     if b < reduced_features_cpu_half[i].shape[0]: 
                         feat_map_for_img_b = reduced_features_cpu_half[i][b] # Shape (k, Hf, Wf)
                         feat_dict[f"layer_{i}"] = feat_map_for_img_b # Already half, CPU
                     
                 if feat_dict: 
                     fpath = make_feat_path(args.output_dir, rel_fname)
                     os.makedirs(os.path.dirname(fpath), exist_ok=True)
                     torch.save(feat_dict, fpath) 
                         
        pbar.update(len(images))

    pbar.close()
    logger.info(f"✓ Done – outputs in {args.output_dir}")


if __name__ == "__main__":
    main()