#!/usr/bin/env python
import os
import sys
import argparse
import cv2
import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm
from torchvision import transforms
from torch.utils.data import DataLoader

# Add the project root to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import your KITTI dataset loader and the DepthProTeacher class.
from datasets.kitti import KittiEigenDataset
from models.depth_pro import DepthPro

def main():
    parser = argparse.ArgumentParser(
        description="Generate teacher pseudo-depth maps and features using DepthProForDepthEstimation."
    )
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to the base KITTI dataset directory (as used in Monodepth2).")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory where depth maps and feature maps will be saved.")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Batch size for processing images.")
    parser.add_argument("--scale", type=float, default=35.0,
                        help="Scale factor to convert predicted depth to an integer representation for saving.")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose output.")
    parser.add_argument("--split", type=str, default="eigen_zhou",
                        choices=["eigen_zhou", "eigen_full"],
                        help="Which KITTI split to use.")
    parser.add_argument("--monodepth_dir", type=str, default=None,
                        help="Path to the Monodepth2 directory. Defaults to parent directory.")
    args = parser.parse_args()
    
    # Determine Monodepth directory
    if args.monodepth_dir is None:
        monodepth_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'monodepth')
    else:
        monodepth_dir = args.monodepth_dir

    # Read file list from the Monodepth split.
    splits_dir = os.path.join(monodepth_dir, "splits")
    filenames_file = os.path.join(splits_dir, args.split, "train_files.txt")
    if not os.path.exists(filenames_file):
        raise FileNotFoundError(f"File list not found: {filenames_file}")
    with open(filenames_file, 'r') as f:
        filenames = [line.strip() for line in f.readlines()]

    # Create output directories.
    depth_output_dir = os.path.join(args.output_dir, "depth")
    features_output_dir = os.path.join(args.output_dir, "features")
    os.makedirs(depth_output_dir, exist_ok=True)
    os.makedirs(features_output_dir, exist_ok=True)

    # Define dataset transform (if needed).
    fixed_transform = transforms.Compose([
        transforms.Resize((364, 1232)),  # Adjust if needed.
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    dataset = KittiEigenDataset(
        data_path=args.data_path,
        split=args.split,
        transform=fixed_transform,
        pseudo_depth_dir=None
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    print("Loading DepthPro teacher model...")
    teacher = DepthPro(model_checkpoint="apple/DepthPro-hf", debug=args.verbose)
    
    total_images = len(dataset)
    print(f"Processing {total_images} images from {args.split} split")
    progress_bar = tqdm(total=total_images, desc="Processing images", unit="img")
    processed_count = 0
    error_count = 0

    for batch in dataloader:
        # Build full image paths for the batch.
        batch_image_paths = [os.path.join(dataset.image_dir, fname) for fname in batch['filename']]
        try:
            # Load images as PIL objects.
            images = [Image.open(path).convert("RGB") for path in batch_image_paths]
        except Exception as e:
            error_count += len(batch['filename'])
            progress_bar.write(f"Error loading images: {str(e)}")
            progress_bar.update(len(batch['filename']))
            continue

        try:
            # Process the batch using teacher; using batch method for efficiency.
            outputs = teacher.predict_depth_batch(images, return_features=True)
            # outputs is a list of dicts, one per image.
            
            # Save results for each image.
            for i, fname in enumerate(batch['filename']):
                # Save depth map.
                depth_tensor = outputs[i]["predicted_depth"]
                depth_map = depth_tensor.detach().cpu().numpy()  # shape (H, W)
                depth_scaled = (depth_map * args.scale).astype(np.uint16)
                depth_output_path = os.path.join(depth_output_dir, fname)
                os.makedirs(os.path.dirname(depth_output_path), exist_ok=True)
                cv2.imwrite(depth_output_path, depth_scaled)
                
                # Save features if available.
                features_for_image = {}
                if "features" in outputs[i]:
                    # For each feature layer, compute a simple mean (or adjust as needed)
                    for j, feat in enumerate(outputs[i]["features"]):
                        feat_np = feat.detach().cpu().numpy()
                        # If feat has channels, compute mean over the channel dimension.
                        if feat_np.ndim == 3:
                            feat_map = feat_np.mean(axis=0)
                        else:
                            feat_map = feat_np
                        features_for_image[f"layer_{j}"] = feat_map
                    features_output_path = os.path.join(features_output_dir, os.path.splitext(fname)[0] + ".npz")
                    os.makedirs(os.path.dirname(features_output_path), exist_ok=True)
                    np.savez_compressed(features_output_path, **features_for_image)
                
                if args.verbose:
                    print(f"Saved depth: {depth_output_path} and features: {features_output_path if features_for_image else 'N/A'}")
                processed_count += 1
        except Exception as e:
            error_count += len(batch['filename'])
            progress_bar.write(f"Error processing batch: {str(e)}")
        
        progress_bar.update(len(batch['filename']))
        progress_bar.set_postfix(processed=processed_count, errors=error_count)
    
    progress_bar.close()
    print(f"\nProcessing complete. {processed_count}/{total_images} images processed successfully.")
    if error_count:
        print(f"{error_count} images failed to process.")

if __name__ == "__main__":
    main()
