"""RGB frames and optional ground truth for the KITTI Eigen test split."""

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from . import SPLITS_DIR


class KittiEigenTestDataset(Dataset):
    def __init__(self, data_path, split="eigen", transform=None, load_depth=True):
        self.data_path = data_path
        self.load_depth = load_depth
        split_dir = SPLITS_DIR / split
        with (split_dir / "test_files.txt").open() as f:
            self.samples = [line.split() for line in f if line.strip()]

        self.gt_path = split_dir / "gt_depths.npz"
        self.gt_data = None
        self.transform = transform or transforms.Compose(
            [
                transforms.Resize((364, 1242)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        folder, frame_id, side = self.samples[idx]
        frame_id = int(frame_id)
        cam = "image_02" if side == "l" else "image_03"
        img_path = os.path.join(self.data_path, folder, f"{cam}/data/{frame_id:010d}.jpg")
        img = Image.open(img_path).convert("RGB")
        inp = self.transform(img)

        if not self.load_depth:
            return {"image": inp, "path": img_path}
        if self.gt_data is None:
            self.gt_data = np.load(self.gt_path)
        key = f"depth_{idx:05d}"
        gt = self.gt_data[key].astype(np.float32)
        gt = torch.from_numpy(gt).unsqueeze(0)

        return {"image": inp, "gt": gt, "path": img_path}
