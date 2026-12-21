import os

import h5py
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

from . import SPLITS_DIR

ImageFile.LOAD_TRUNCATED_IMAGES = True


class KittiEigenDataset(Dataset):
    """
    KITTI Dataset supporting lazy opening of HDF5 depth and feature files.
    Args:
        data_path (str): Path to the KITTI raw images.
        split (str): Monodepth2 split name.
        transform (callable, optional): Transform for images.
        depth_dir (str, optional): Fallback directory for .pt depths.
        feature_dir (str, optional): Fallback directory for .pt features.
        depth_h5 (str, optional): Path to HDF5 with depth dataset.
        feature_h5 (str, optional): Path to HDF5 with features group.
    """

    def __init__(
        self,
        data_path: str,
        split: str = "eigen_zhou",
        transform=None,
        depth_dir: str | None = None,
        feature_dir: str | None = None,
        depth_h5: str | None = None,
        feature_h5: str | None = None,
    ):
        self.data_path = data_path
        self.split = split
        self.transform = transform
        self.resize_transform = transforms.Resize((364, 1242))
        self.normalize_transform = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        self.depth_dir = depth_dir
        self.feature_dir = feature_dir
        # store HDF5 paths, lazy open handles
        self.depth_h5_path = depth_h5
        self.feature_h5_path = feature_h5
        self.h5_depth = None
        self.h5_feats = None

        # load split filenames
        split_file = SPLITS_DIR / split / "train_files.txt"
        if not os.path.isfile(split_file):
            raise FileNotFoundError(f"Split file not found: {split_file}")
        with open(split_file) as f:
            self.filenames = [line.strip() for line in f if line.strip()]

        self.img_paths = []
        for item in self.filenames:
            folder, frame_str, side = item.split()
            frame_id = int(frame_str)
            cam = "image_02" if side == "l" else "image_03"
            rel_path = os.path.join(folder, f"{cam}/data/{frame_id:010d}.jpg")
            self.img_paths.append((os.path.join(self.data_path, rel_path), rel_path))

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        # Initialize HDF5 connections only when needed and only once per worker
        if self.depth_h5_path and self.h5_depth is None:
            self._init_h5_depth()
        if self.feature_h5_path and self.h5_feats is None:
            self._init_h5_feats()

        img_path, rel_img_path = self.img_paths[idx]

        with Image.open(img_path) as source:
            img = source.convert("RGB")
        if self.transform is not None:
            img_t = self.transform(img)
        else:
            img_t = self.normalize_transform(
                transforms.functional.to_tensor(self.resize_transform(img))
            )
        # Teacher generation needs only the RGB frame and its relative path.
        if self.h5_depth is None and self.depth_dir is None:
            return {"image": img_t, "filename": rel_img_path}

        # load depth
        if self.h5_depth is not None:
            d_arr = self.h5_depth[idx]  # numpy (H,W)
            depth = torch.from_numpy(d_arr).float().unsqueeze(0)
        else:
            depth = self._load_depth_pt(rel_img_path)

        # Optimized feature loading
        feats = None
        if self.h5_feats is not None:
            feats = {}
            # Directly access datasets to avoid dictionary lookups
            for layer_name, dataset in self.feat_datasets.items():
                arr = dataset[idx]  # Direct access is faster
                feats[layer_name] = torch.from_numpy(arr).float()
        elif self.feature_dir:
            feats = self._load_feat_pt(rel_img_path)

        sample = {"image": img_t, "depth": depth, "filename": rel_img_path}
        if feats is not None:
            sample["features"] = feats
        return sample

    def _init_h5_depth(self):
        self.h5_depth = h5py.File(self.depth_h5_path, "r", swmr=True)["depth"]

    def _init_h5_feats(self):
        h5 = h5py.File(self.feature_h5_path, "r", swmr=True)
        self.h5_feats = h5["features"]
        # Create a dictionary mapping layer names to datasets directly
        self.feat_datasets = {layer: self.h5_feats[layer] for layer in self.h5_feats}

    def _load_depth_pt(self, rel_img_path):
        pt_path = os.path.join(self.depth_dir, "depth", rel_img_path)[:-4] + ".pt"
        if os.path.exists(pt_path):
            d = torch.load(pt_path).float()
            return d.unsqueeze(0) if d.ndim == 2 else d
        else:
            raise FileNotFoundError(pt_path)

    def _load_feat_pt(self, rel_img_path):
        pt_path = os.path.join(self.feature_dir, "features", rel_img_path)[:-4] + ".pt"
        if os.path.exists(pt_path):
            return torch.load(pt_path)
        raise FileNotFoundError(pt_path)
