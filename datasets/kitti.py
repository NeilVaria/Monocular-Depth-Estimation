import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class KittiEigenDataset(Dataset):
    def __init__(self,
                 data_path: str,
                 split: str = 'eigen_zhou',
                 transform=None,
                 depth_dir: str = None,
                 feature_dir: str = None):
        """
        KITTI Dataset for depth estimation using Monodepth2 splits.

        Args:
            data_path (str): Path to the KITTI raw images.
            split (str): 'eigen_zhou', 'eigen_full', etc.
            transform (callable, optional): Transform to be applied on each image.
            depth_dir (str, optional): Root dir containing teacher depth tensors under depth/... (.pt files)
            feature_dir (str, optional): Root dir containing teacher feature tensors under features/... (.pt files)
        """
        self.data_path   = data_path
        self.split       = split
        self.transform   = transform or transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        self.depth_dir   = depth_dir
        self.feature_dir = feature_dir

        # locate the Monodepth2 splits folder (assumed sibling of data_path)
        monodepth_dir = os.path.dirname(os.path.dirname(__file__))
        splits_dir    = os.path.join(monodepth_dir, "monodepth", "splits")
        split_file    = os.path.join(splits_dir, split, "train_files.txt")
        if not os.path.isfile(split_file):
            raise FileNotFoundError(f"Split file not found at {split_file}")
        with open(split_file, 'r') as f:
            self.filenames = [l.strip() for l in f]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        # parse monodepth line: folder frame_id side
        folder, frame_str, side = self.filenames[idx].split()
        frame_id = int(frame_str)
        cam      = 'image_02' if side == 'l' else 'image_03'

        # build relative path: e.g. "2011_09_26/.../data/0000000005.jpg"
        rel_img_path = os.path.join(folder, f"{cam}/data", f"{frame_id:010d}.jpg")
        img_path     = os.path.join(self.data_path, rel_img_path)

        # load image
        try:
            img = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            # try .png fallback
            alt = img_path.replace('.jpg', '.png')
            if os.path.exists(alt):
                img = Image.open(alt).convert('RGB')
            else:
                raise

        # apply image transform
        img_t = self.transform(img)

        # helper: derive base path (no extension) so we can swap in .pt
        rel_base = os.path.splitext(rel_img_path)[0]

        # --- Load teacher depth (torch tensor) ---
        if self.depth_dir:
            depth_path_pt = os.path.join(self.depth_dir, 'depth', rel_base + '.pt')
            if os.path.exists(depth_path_pt):
                depth = torch.load(depth_path_pt)           # assume shape [1, H, W] or [H, W]

                # Normalize depth to [0, 1] range according to KITTI Eigen–Zhou
                depth = torch.clamp(depth, min=0.0, max=80.0)
                depth = depth/80.0                         # scale to [0,1]]

                if depth.ndim == 2:                         # make sure it's [1, H, W]
                    depth = depth.unsqueeze(0)
            else:
                # fallback zero‐tensor same size as Eigen–Zhou (364×1242)
                depth = torch.zeros((1, 364, 1242), dtype=torch.float32)
        else:
            depth = torch.zeros((1, 364, 1242), dtype=torch.float32)

        # --- Load teacher features (torch tensor dict) ---
        features_dict = None
        if self.feature_dir:
            feat_path_pt = os.path.join(self.feature_dir, 'features', rel_base + '.pt')
            if os.path.exists(feat_path_pt):
                features_dict = torch.load(feat_path_pt)
                # expect a dict of Tensors
            # else: leave features_dict as None

        sample = {
            'image': img_t,
            'depth': depth,
            'filename': rel_img_path
        }
        if features_dict is not None:
            sample['features'] = features_dict

        return sample
