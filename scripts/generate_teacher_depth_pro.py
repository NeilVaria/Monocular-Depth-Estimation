#!/usr/bin/env python
"""
generate_teacher_depth_pro.py
Create Depth-Pro pseudo-depth tensors and FULL 24x24 intermediate feature maps
(all channels) for the KITTI Eigen split. Saves features as 
dict {layer_i: feature_map (D, 24, 24)}.
"""
import os
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from PIL import Image 

# Make sure this points to the file containing the updated DepthProTeacher class
from models.depth_pro import DepthProTeacher 
from datasets.kitti import KittiEigenDataset 

def identity(img):
    # no-op transform: return raw PIL image
    return img

def collate_pil(batch):
    return {
        "image":    [d["image"]    for d in batch],
        "filename": [d["filename"] for d in batch],
    }

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description="Generate DepthPro teacher depth & FULL 24x24 features.")
    p.add_argument("--data_path",   required=True,
                     help="root of KITTI raw images")
    p.add_argument("--out_dir",     required=True, 
                     help="where to write depth/ and features/ subfolders")
    p.add_argument("--batch_size",  type=int, default=4)
    p.add_argument("--split",       default="eigen_zhou", 
                     choices=["eigen_zhou", "eigen_full"]) 
    p.add_argument("--num_workers", type=int, default=8) 
    args = p.parse_args()

    # --- Dataset & Loader ---
    ds = KittiEigenDataset(
        data_path   = args.data_path,
        split       = args.split,
        transform   = identity, 
        depth_dir   = None, 
        feature_dir = None, 
    )
    loader = DataLoader(
        ds,
        batch_size      = args.batch_size,
        shuffle         = False,
        num_workers     = args.num_workers,
        pin_memory      = True,
        collate_fn      = collate_pil,
        prefetch_factor = 2 if args.num_workers > 0 else None,
    )

    # --- Teacher model ---
    # Instantiate the class using DepthForEstimation model now
    print("Initializing DepthProTeacher (using head model)...")
    teacher = DepthProTeacher() 
    if teacher.device.type == "cuda":
         torch.backends.cudnn.benchmark        = True
         torch.backends.cuda.matmul.allow_tf32 = True
         print("✓ CUDA backend optimizations enabled")
    print(f"Teacher initialized on device: {teacher.device}")

    # --- Output folders ---
    depth_root = os.path.join(args.out_dir, "depth")
    feat_root  = os.path.join(args.out_dir, "features") 
    os.makedirs(depth_root, exist_ok=True)
    os.makedirs(feat_root,  exist_ok=True)
    print(f"Outputting depth to: {depth_root}")
    print(f"Outputting features to: {feat_root}")


    pbar = tqdm(total=len(ds), desc=f"Generating {args.split}", unit="img")

    for batch_idx, batch in enumerate(loader): 
        imgs = batch["image"]   
        rels = batch["filename"] 

        try:
             # ---- Use the predict_batch method ----
             # Expects depths and the list of full feature layers
             depths, list_of_full_feature_layers = teacher.predict_batch(imgs) # <-- Expect both again
             
        except Exception as e:
             print(f"\nError processing batch {batch_idx+1} starting with {rels[0]}: {e}")
             pbar.update(len(imgs))
             continue 

        # --- Save per-image ---
        # Use length of depths list to determine successfully processed items in batch
        batch_size_processed = len(depths) 

        if not list_of_full_feature_layers: 
             # Save only depths if features failed/were not extracted
             for b in range(batch_size_processed):
                 rel = rels[b]
                 out_d = os.path.join(depth_root, rel).replace(".jpg", ".pt").replace(".png", ".pt")
                 os.makedirs(os.path.dirname(out_d), exist_ok=True)
                 torch.save(depths[b].half(), out_d) 
             pbar.update(len(imgs))
             continue

        # --- If features were extracted, save both ---
        num_layers = len(list_of_full_feature_layers)

        for b in range(batch_size_processed):
            rel = rels[b]
            
            # 1) depth (save as half)
            out_d = os.path.join(depth_root, rel).replace(".jpg", ".pt").replace(".png", ".pt")
            os.makedirs(os.path.dirname(out_d), exist_ok=True)
            torch.save(depths[b].half(), out_d) 

            # 2) dict of FULL multi-channel feature maps (save as half)
            out_f = os.path.join(feat_root, rel).replace(".jpg", ".pt").replace(".png", ".pt")
            os.makedirs(os.path.dirname(out_f), exist_ok=True)
            
            feat_dict = {}
            for i in range(num_layers):
                # list_of_full_feature_layers[i] is shape (B, D, 24, 24), CPU tensor
                if b < list_of_full_feature_layers[i].shape[0]: 
                     # Extract the full feature map for image 'b' from layer 'i'
                     feat_map_for_img_b = list_of_full_feature_layers[i][b] # Shape (D, 24, 24)
                     # *** Save the full D x 24 x 24 tensor ***
                     feat_dict[f"layer_{i}"] = feat_map_for_img_b.half() # Save as half precision
                
            if feat_dict: 
                 torch.save(feat_dict, out_f)

        pbar.update(len(imgs)) 

    pbar.close()
    print(f"\n✓ Finished generating depth & full features – outputs in {args.out_dir}")


if __name__ == "__main__":
    main()