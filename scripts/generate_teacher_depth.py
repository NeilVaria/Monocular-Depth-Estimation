#!/usr/bin/env python
import os
import sys
import argparse
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

# Add the root directory of the project to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import your dataset loader
from datasets.kitti import KittiEigenDataset
# Import your DepthAnythingV2 teacher model
from models.depth_anything import DepthAnythingV2

def main():
    parser = argparse.ArgumentParser(
        description="Generate teacher pseudo-depth maps and reconstructed feature maps using DepthAnythingV2 on KITTI Eigen train images."
    )
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to the base KITTI dataset directory (same as used in Monodepth2).")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory where the pseudo-depth maps and feature maps will be saved.")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Batch size for processing images.")
    parser.add_argument("--scale", type=float, default=35.0,
                        help="Scaling factor to convert predicted depth (meters) to an integer representation for saving.")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose output.")
    parser.add_argument("--split", type=str, default="eigen_zhou",
                        choices=["eigen_zhou", "eigen_full"],
                        help="Which Monodepth split to use.")
    parser.add_argument("--monodepth_dir", type=str, default=None,
                        help="Path to Monodepth2 directory (to access splits). If not provided, will look in parent directory.")
    args = parser.parse_args()
    
    # Determine Monodepth directory
    if args.monodepth_dir is None:
        monodepth_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'monodepth')
    else:
        monodepth_dir = args.monodepth_dir
    
    # Load file list from Monodepth split
    splits_dir = os.path.join(monodepth_dir, "splits")
    filenames_file = os.path.join(splits_dir, args.split, "train_files.txt")
    if not os.path.exists(filenames_file):
        raise FileNotFoundError(f"Could not find training file list at {filenames_file}")
    with open(filenames_file, 'r') as f:
        filenames = [line.strip() for line in f.readlines()]
    
    # Create output directories
    depth_output_dir = os.path.join(args.output_dir, "depth")
    features_output_dir = os.path.join(args.output_dir, "features")
    os.makedirs(depth_output_dir, exist_ok=True)
    os.makedirs(features_output_dir, exist_ok=True)

    fixed_transform = transforms.Compose([
        transforms.Resize((364, 1232)),  # (height, width)
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    # Initialize the dataset with appropriate split
    dataset = KittiEigenDataset(
        data_path=args.data_path,
        split=args.split,
        transform=fixed_transform,
        pseudo_depth_dir=None,
    )
    
    # Create a DataLoader with multi-worker loading
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=8, pin_memory=True)
    
    # Load the teacher model
    print("Loading DepthAnythingV2 teacher model...")
    teacher = DepthAnythingV2(debug=False)
    
    total_images = len(dataset)
    print(f"Processing {total_images} images from {args.split} split")
    progress_bar = tqdm(total=total_images, desc="Processing images", unit="img")
    processed_count = 0
    error_count = 0
    
    for batch in dataloader:
        # Create full image paths for the current batch.
        batch_image_paths = [os.path.join(dataset.image_dir, fname) for fname in batch['filename']]
        try:
            # Process the entire batch in one forward pass with features returned.
            result = teacher.predict_depth_batch(batch_image_paths, return_features=True)
            
            # Transfer the entire batch of depth maps to CPU once.
            depth_batch = result["depth"].detach().cpu().numpy()  # Shape: (B, H, W)
            
            # Transfer each feature layer's batch to CPU once.
            features_np = {}
            for key, feat in enumerate(result["features"]):
                features_np[f"layer_{key}"] = feat.detach().cpu().numpy()  # Shape: (B, C, H_feat, W_feat)
            
            # Save outputs for each image in the batch.
            for idx, fname in enumerate(batch['filename']):
                # Save depth map.
                depth_map = depth_batch[idx]  # (H, W)
                depth_output_path = os.path.join(depth_output_dir, fname)
                os.makedirs(os.path.dirname(depth_output_path), exist_ok=True)
                depth_scaled = (depth_map * args.scale).astype(np.uint16)
                cv2.imwrite(depth_output_path, depth_scaled)
                
                # Save features for the current image.
                # Instead of saving the full feature maps, we compute the mean across channels.
                features_for_image = {}
                for key in features_np:
                    # features_np[key] has shape (B, C, H_feat, W_feat)
                    # Compute mean across channels, resulting in (H_feat, W_feat)
                    mean_feature = features_np[key][idx].mean(axis=0)
                    features_for_image[key] = mean_feature
                
                features_output_path = os.path.join(features_output_dir, os.path.splitext(fname)[0] + ".npz")
                os.makedirs(os.path.dirname(features_output_path), exist_ok=True)
                np.savez_compressed(features_output_path, **features_for_image)
                
                if args.verbose:
                    print(f"Saved depth to {depth_output_path} and features to {features_output_path}")
                
                processed_count += 1
                
        except Exception as e:
            error_count += len(batch['filename'])
            tqdm.write(f"Error processing batch: {str(e)}")
        
        progress_bar.update(len(batch['filename']))
        progress_bar.set_postfix(processed=processed_count, errors=error_count)
    
    progress_bar.close()
    print(f"\nProcessing complete. {processed_count}/{total_images} images processed successfully.")
    if error_count > 0:
        print(f"{error_count} images failed to process.")

if __name__ == "__main__":
    main()
