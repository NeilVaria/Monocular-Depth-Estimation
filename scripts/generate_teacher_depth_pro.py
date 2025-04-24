#!/usr/bin/env python
"""
generate_teacher_depth_pro.py
Create Depth-Pro pseudo-depth tensors and per-patch (channel-mean) feature maps
for the KITTI Eigen split – half-precision end-to-end, no full-res feature saving,
and save each image’s features as a dict {layer_i: feature_map} at 23×78 resolution.
"""
import os
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from datasets.kitti import KittiEigenDataset
from models.depth_pro import DepthProTeacher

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
    p = argparse.ArgumentParser()
    p.add_argument("--data_path",   required=True,
                   help="root of KITTI raw images")
    p.add_argument("--out_dir",     required=True,
                   help="where to write depth/ and features/ subfolders")
    p.add_argument("--batch_size",  type=int, default=4)
    p.add_argument("--split",       default="eigen_zhou")
    p.add_argument("--num_workers", type=int, default=0)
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
        prefetch_factor = 2,
        collate_fn      = collate_pil,
    )

    # --- Teacher model ---
    teacher = DepthProTeacher()
    teacher.model = teacher.model.half().eval()
    try:
        teacher.model = torch.compile(
            teacher.model, backend="inductor", mode="reduce-overhead"
        )
    except Exception:
        pass

    device = teacher.device
    if device.type == "cuda":
        torch.backends.cudnn.benchmark        = True
        torch.backends.cuda.matmul.allow_tf32 = True
        print("✓  CUDA fp16 enabled")
    else:
        print("✓  CPU fallback – will be slow!")

    # --- Output folders ---
    depth_root = os.path.join(args.out_dir, "depth")
    feat_root  = os.path.join(args.out_dir, "features")
    os.makedirs(depth_root, exist_ok=True)
    os.makedirs(feat_root,  exist_ok=True)

    pbar = tqdm(total=len(ds), desc="Generating", unit="img")

    for batch in loader:
        imgs = batch["image"]      # list of PIL images
        rels = batch["filename"]   # list of relative paths

        # ---- preprocess → half-precision, channel-last
        inputs = teacher.processor(images=imgs, return_tensors="pt")
        pix = inputs["pixel_values"].to(
            device,
            dtype=torch.float16,
            non_blocking=True,
            memory_format=torch.channels_last
        )  # (B,3,H,W)

        # ---- forward
        outs = teacher.model(pix, output_hidden_states=True)

        # ---- depths: list of H×W → half + CPU
        dp = teacher.processor.post_process_depth_estimation(
            outs,
            target_sizes=[im.size[::-1] for im in imgs]
        )
        depths = [d["predicted_depth"].half().cpu() for d in dp]

        # ---- per-patch channel-mean features at 23×78
        hs         = outs.hidden_states[1:]                   # tuple of 24 layers: each (B, gh*gw, D)
        patch_size = teacher.model.config.patch_size          # e.g. 16
        B, _, H_in, W_in = pix.shape
        gh, gw     = H_in // patch_size, W_in // patch_size   # → expected (23,78)

        # build one-channel map per layer
        maps = []
        for h in hs:
            # h[:,1:,:] → (B, gh*gw, D) → reshape to (B, gh, gw, D) → mean→ (B, gh, gw)
            feat = (
                h[:, 1:, :]
                 .reshape(B, gh, gw, -1)
                 .mean(dim=-1)
            )
            maps.append(feat)

        # stack into (B, num_layers, gh, gw), then half‐precision + CPU
        patch_feats = torch.stack(maps, dim=1).half().cpu()

        # --- Save per-image ---
        for b, rel in enumerate(rels):
            # 1) depth
            out_d = os.path.join(depth_root, rel).replace(".jpg", ".pt")
            os.makedirs(os.path.dirname(out_d), exist_ok=True)
            torch.save(depths[b], out_d)

            # 2) dict of single-channel 23×78 maps
            out_f = os.path.join(feat_root, rel).replace(".jpg", ".pt")
            os.makedirs(os.path.dirname(out_f), exist_ok=True)

            feat_dict = {
                f"layer_{i}": patch_feats[b, i]
                for i in range(patch_feats.size(1))
            }
            torch.save(feat_dict, out_f)

        pbar.update(len(imgs))

    pbar.close()
    print("✓ Finished – outputs in", args.out_dir)


if __name__ == "__main__":
    main()
