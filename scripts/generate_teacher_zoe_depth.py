# generate_teacher_zoe_depth.py
#!/usr/bin/env python
"""
generate_teacher_zoe_depth.py
Create ZoeDepth pseudo-depth tensors and REDUCED feature maps
using the ZoeDepthTeacher class.
"""
import os
import sys
import argparse
import logging
import traceback # Added for error logging

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from PIL import Image

# --- Path setup (same as your original script) ---
script_dir = os.path.dirname(__file__) if "__file__" in locals() else "."
project_root = os.path.join(script_dir, '..')
if os.path.abspath(project_root) not in sys.path:
     if os.path.isdir(project_root):
         sys.path.append(os.path.abspath(project_root))
         print(f"Added {os.path.abspath(project_root)} to sys.path")
     else:
         print(f"Warning: Project root '{project_root}' not found relative to script '{script_dir}'. Imports might fail.")

# --- Import your dataset loader and NEW model class ---
try:
    from datasets.kitti import KittiEigenDataset
    from models.zoe_depth_teacher import ZoeDepthTeacher # Import the updated class
except ImportError as e:
     print(f"Error importing modules. Make sure paths are correct and dependencies are installed: {e}")
     sys.exit(1)


# ---------------------- Logging Setup (Adapt log file name) ----------------------
LOG_FILE = "generate_teacher_zoe_depth.log"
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

# --- Helper functions (same as your original script) ---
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
        description="Generate teacher depth & reduced features using ZoeDepthTeacher class."
    )
    parser.add_argument("--data_path",   required=True,
                        help="Path to the base KITTI dataset directory.")
    parser.add_argument("--output_dir",  required=True,
                        help="Directory where depth/ and features/ subdirs will be created.")
    # *** Update default model name ***
    parser.add_argument("--model_name",  default="Intel/zoedepth-nyu-kitti",
                        help="HuggingFace model identifier for ZoeDepthTeacher.")
    parser.add_argument("--batch_size",  type=int, default=4)
    parser.add_argument("--split",       default="eigen_zhou",
                        choices=["eigen_zhou", "eigen_full"])
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--target_channels", type=int, default=8,
                        help="Target number of channels for features (0 or None to disable reduction).")
    args = parser.parse_args()

    target_channels_arg = args.target_channels if args.target_channels > 0 else None

    # --- Dataset & Loader (Uses existing KittiEigenDataset) ---
    dataset = KittiEigenDataset(
        data_path=args.data_path,
        split=args.split,
        transform=identity, # Pass PIL images directly to the teacher class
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

    # --- Model (Instantiate the updated ZoeDepthTeacher) ---
    logger.info(f"Loading ZoeDepthTeacher model: {args.model_name}")
    teacher = ZoeDepthTeacher(model_name=args.model_name, debug=False)
    logger.info(f"Teacher model loaded on {teacher.device}")

    # --- Output Setup ---
    features_output_dir = os.path.join(args.output_dir, "features")
    depth_output_dir = os.path.join(args.output_dir, "depth") # Define explicitly
    logger.info(f"Outputting depth to: {depth_output_dir}")
    if target_channels_arg:
        logger.info(f"Outputting REDUCED ({target_channels_arg}-ch) features to: {features_output_dir}")
    else:
         logger.info(f"Outputting FULL features to: {features_output_dir}")

    pbar = tqdm(total=len(dataset), desc=f"Generating {args.split}", unit="img")

    # --- Main Loop ---
    processed_count = 0
    error_count = 0
    for batch in loader:
        images = batch["image"]
        filenames = batch["filename"]

        # ---- Call NEW teacher method ----
        try:
            res = teacher.predict_batch(
                images,
                return_features=True,
                target_channels=target_channels_arg
            )
        except Exception as e:
             logger.error(f"Error processing batch starting with {filenames[0]}: {e}")
             traceback.print_exc()
             error_count += len(images)
             pbar.update(len(images))
             continue # Skip this batch

        depth_batch_cpu  = res.get("depth")
        features_cpu = res.get("features")

        # ---- save to disk ----
        if depth_batch_cpu is None:
             logger.warning(f"Skipping batch starting with {filenames[0]} - No depth returned.")
             error_count += len(images)
             pbar.update(len(images))
             continue

        batch_size_processed = depth_batch_cpu.shape[0]

        for b in range(batch_size_processed):
             if b >= len(filenames):
                 logger.warning(f"Index mismatch: b={b}, len(filenames)={len(filenames)}")
                 break
             rel_fname = filenames[b]

             try:
                 # --- Depth ---
                 dpath = make_depth_path(args.output_dir, rel_fname)
                 os.makedirs(os.path.dirname(dpath), exist_ok=True)
                 torch.save(depth_batch_cpu[b], dpath)

                 # --- Reduced/Full Features ---
                 if features_cpu:
                     feat_dict = {}
                     for i in range(len(features_cpu)):
                         # Check if feature map exists for this item in batch
                         if b < features_cpu[i].shape[0]:
                             feat_map_for_img_b = features_cpu[i][b]
                             feat_dict[f"layer_{i}"] = feat_map_for_img_b
                         # else: # Logged inside predict_batch now
                             # logger.warning(f"Index {b} out of bounds for feature layer {i} (Shape: {features_cpu[i].shape}) in file {rel_fname}")

                     if feat_dict:
                         fpath = make_feat_path(args.output_dir, rel_fname)
                         os.makedirs(os.path.dirname(fpath), exist_ok=True)
                         torch.save(feat_dict, fpath)
                     # else: # Logged inside predict_batch now
                         # logger.warning(f"Feature list was present but feat_dict is empty for file {rel_fname}")
                 processed_count += 1
             except Exception as e:
                  logger.error(f"Error SAVING file {rel_fname}: {e}")
                  traceback.print_exc()
                  error_count +=1


        pbar.update(len(images)) # Update progress bar by the number of items attempted in the batch

    pbar.close()
    logger.info(f"✓ Done.")
    logger.info(f"  Processed successfully: {processed_count}")
    logger.info(f"  Errors/Skipped: {error_count}")
    logger.info(f"  Outputs in: {args.output_dir}")


if __name__ == "__main__":
    main()