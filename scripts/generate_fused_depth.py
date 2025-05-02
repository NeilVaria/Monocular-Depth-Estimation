# scripts/generate_fused_depth.py
import torch
import torch.nn as nn
import os
import argparse
from torch.utils.data import DataLoader, default_collate
from tqdm import tqdm
import time

# --- Adjust imports ---
from datasets.meta_dataset import KittiMetaDataset # Use the same dataset class
from models.meta_learner_net import MetaLearnerNet

# Define the collate function again for this script
def meta_collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch: return None
    return default_collate(batch)

@torch.inference_mode()
def generate_fused(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Load Trained Meta-Learner ---
    print(f"Loading trained meta-learner from: {args.checkpoint_path}")
    # Ensure num_teachers matches the number of dirs provided
    num_teachers = len(args.teacher_dirs)
    model = MetaLearnerNet(num_teachers=num_teachers).to(device)
    model.load_state_dict(torch.load(args.checkpoint_path, map_location=device))
    model.eval()
    print("Model loaded successfully.")

    # --- Dataset ---
    print("Loading dataset...")
    # Load data for the split you want to generate outputs for
    # Set load_gt=False as GT is not needed for inference
    dataset = KittiMetaDataset(
        data_path=args.data_path,
        split=args.generate_split,
        teacher_depth_dirs=args.teacher_dirs,
        ground_truth_base_dir=args.gt_dir, # Still needed for path logic maybe
        load_gt=False
    )
    print(f"Dataset size for generation: {len(dataset)}")
    if len(dataset) == 0:
        print("Error: Dataset is empty.")
        return

    # --- DataLoader ---
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, collate_fn=meta_collate_fn
    )

    # --- Output Directory ---
    output_depth_dir = os.path.join(args.output_dir, "depth")
    os.makedirs(output_depth_dir, exist_ok=True)
    print(f"Saving fused depths to: {output_depth_dir}")

    # --- Generation Loop ---
    pbar = tqdm(loader, desc=f"Generating fused depth for '{args.generate_split}'", unit="batch")
    start_time = time.time()
    count = 0
    for batch in pbar:
        if batch is None: continue

        # Input shape: [B, N_Teach, 1, H, W]
        teacher_depths_norm = batch['teacher_depths'].to(device)
        filenames = batch['filename']

        # Squeeze channel dim if needed -> [B, N_Teach, H, W]
        if teacher_depths_norm.dim() == 5 and teacher_depths_norm.shape[2] == 1:
             meta_input = teacher_depths_norm.squeeze(2)
        elif teacher_depths_norm.dim() == 4:
             meta_input = teacher_depths_norm
        else: continue # Skip if shape is wrong

        # Predict fused depth (METRIC)
        fused_pred_metric = model(meta_input) # Output: [B, 1, H, W]

        # Save each prediction
        for i in range(fused_pred_metric.shape[0]):
            if i >= len(filenames): break # Safety check
            rel_fname = filenames[i]
            # Construct output path
            # Assumes rel_fname format: 2011_09_26/2011_09_26_drive_0005_sync/image_02/data/0000000005.jpg (or .png)
            base_rel_path = os.path.splitext(rel_fname)[0] # Removes extension
            # Create path like: <output_dir>/depth/2011_09_26/2011_09_26_drive_0005_sync/image_02/data/0000000005.pt
            out_path = os.path.join(output_depth_dir, base_rel_path + '.pt')

            os.makedirs(os.path.dirname(out_path), exist_ok=True)

            # Save the fused METRIC depth tensor
            torch.save(fused_pred_metric[i].cpu(), out_path) # Save single tensor [1, H, W] to CPU
            count += 1

    end_time = time.time()
    print(f"\n✓ Finished generation.")
    print(f"  Generated {count} fused depth maps in {end_time - start_time:.2f} seconds.")
    print(f"  Outputs saved in {output_depth_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Fused Depth Maps using Trained Meta-Learner")
    parser.add_argument("--data_path", required=True, help="Path to KITTI raw data (for file structure)")
    parser.add_argument("--generate_split", required=True, help="Dataset split to generate outputs for (e.g., eigen_zhou, eigen_test)")
    parser.add_argument("--teacher_dirs", required=True, nargs='+', help="List of directories containing teacher depth outputs")
    parser.add_argument("--gt_dir", required=True, help="Base directory containing KITTI GT depth (needed by dataset for path structure)")
    parser.add_argument("--checkpoint_path", required=True, help="Path to the TRAINED meta-learner checkpoint (.pth file)")
    parser.add_argument("--output_dir", required=True, help="Directory to save the fused depth outputs (will create a 'depth' subdir)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for generation")
    parser.add_argument("--num_workers", type=int, default=4, help="Dataloader workers")
    args = parser.parse_args()

    # Example usage:
    # python scripts/generate_fused_depth.py --data_path E:/kitti/raw \
    #  --generate_split eigen_test \
    #  --teacher_dirs E:/output/teacher1 E:/output/teacher2 E:/output/teacher3 \
    #  --gt_dir E:/Projects/final_year_project/data/ground_truths \
    #  --checkpoint_path ./meta_learner_chkpts/meta_learner_best.pth \
    #  --output_dir ./fused_teacher_outputs \
    #  --batch_size 16

    generate_fused(args)