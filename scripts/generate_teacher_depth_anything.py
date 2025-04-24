#!/usr/bin/env python
import os
import sys
import argparse
import time
import logging
from statistics import mean

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from PIL import Image
from torchvision import transforms

# Add the root directory of the project to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import your dataset loader
from datasets.kitti import KittiEigenDataset
# Import your DepthAnythingV2 teacher model
from models.depth_anything import DepthAnythingV2

# ---------------------- Logging Setup ----------------------
LOG_FILE = "generate_teacher_depth_anything.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE),
    ],
)
logger = logging.getLogger(__name__)


def identity(img):
    # no-op transform: return raw PIL image
    return img


def collate_pil(batch):
    return {
        "image":    [d["image"]    for d in batch],
        "filename": [d["filename"] for d in batch],
    }


def make_depth_path(fname):
    return os.path.join("depth", fname).rsplit('.', 1)[0] + '.pt'


def make_feat_path(fname):
    return os.path.join("features", fname).rsplit('.', 1)[0] + '.pt'


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Generate teacher pseudo-depth maps and reconstructed feature maps using DepthAnythingV2 on KITTI Eigen train images."
    )
    parser.add_argument("--data_path",   required=True,
                        help="Path to the base KITTI dataset directory.")
    parser.add_argument("--output_dir",  required=True,
                        help="Directory where outputs will be saved.")
    parser.add_argument("--batch_size",  type=int, default=2)
    parser.add_argument("--split",       default="eigen_zhou",
                        choices=["eigen_zhou", "eigen_full"])
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    # prepare output dirs
    depth_output_dir    = os.path.join(args.output_dir, "depth")
    features_output_dir = os.path.join(args.output_dir, "features")
    os.makedirs(depth_output_dir, exist_ok=True)
    os.makedirs(features_output_dir, exist_ok=True)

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
        prefetch_factor=2,
    )

    # --- Model ---
    logger.info("Loading DepthAnythingV2 teacher model...")
    teacher = DepthAnythingV2(debug=False)

    total = len(dataset)
    logger.info(f"Processing {total} images from split '{args.split}'")
    pbar = tqdm(total=total, desc="Processing images", unit="img")

    batch_times = []
    for batch_idx, batch in enumerate(loader, 1):
        t0 = time.time()
        images = batch["image"]    # list of PIL images
        t1 = time.time()

        # ---- forward + feature extraction ----
        res = teacher.predict_depth_batch(images, return_features=True)
        t2 = time.time()

        depth_batch  = res["depth"].detach().cpu()           # (B, H, W)
        feature_maps = res["features"]                      # list of (B, C, Hf, Wf)
        t3 = time.time()

        # ---- mean over channels for each feature map ----
        mean_feats = [f.mean(1).cpu() for f in feature_maps]
        t4 = time.time()

        # ---- save to disk ----
        for b, fname in enumerate(batch["filename"]):
            # depth
            dpath = os.path.join(depth_output_dir, make_depth_path(fname))
            os.makedirs(os.path.dirname(dpath), exist_ok=True)
            torch.save(depth_batch[b], dpath)

            # features
            fdict = {f"layer_{i}": mean_feats[i][b] for i in range(len(mean_feats))}
            fpath = os.path.join(features_output_dir, make_feat_path(fname))
            os.makedirs(os.path.dirname(fpath), exist_ok=True)
            torch.save(fdict, fpath)
        t5 = time.time()

        # record timings
        total_time = t5 - t0
        batch_times.append(total_time)
        avg50 = mean(batch_times[-50:])
        logger.info(
            f"[Batch {batch_idx}/{(total + args.batch_size -1)//args.batch_size}] "
            f"load {t1-t0:.3f}s  forward {t2-t1:.3f}s  "
            f"post {t3-t2:.3f}s  mean {t4-t3:.3f}s  save {t5-t4:.3f}s  "
            f"total {total_time:.3f}s  avg50 {avg50:.3f}s"
        )

        pbar.update(len(images))

    pbar.close()
    logger.info(f"Done – outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
