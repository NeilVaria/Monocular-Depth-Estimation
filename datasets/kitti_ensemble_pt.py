import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class KittiEnsembleDataset(Dataset):
    """
    Dataset that loads 3 teacher .pt depth maps + KITTI sparse GT,
    resizing only if their resolution differs from 364×1242.

    Args:
        data_path (str): root of your KITTI data (with 'ground_truths')
        split (str): Monodepth2 split, e.g. 'eigen_zhou'
        teacher_dirs (List[str]): three dirs containing teacher outputs
        transform (callable, optional): for loading RGB
    """
    TARGET_SIZE = (364, 1242)

    def __init__(self,
                 data_path: str,
                 split: str,
                 teacher_dirs: list,
                 transform=None):
        self.data_path    = data_path
        self.teacher_dirs = teacher_dirs
        self.transform    = transform

        # ground‐truth base folder
        self.gt_root = os.path.join(data_path, "ground_truths", "image_02")

        # load split file
        monodepth_dir = os.path.dirname(os.path.dirname(__file__))
        splits_dir    = os.path.join(monodepth_dir, "monodepth", "splits")
        split_file    = os.path.join(splits_dir, split, "train_files.txt")
        if not os.path.isfile(split_file):
            raise FileNotFoundError(f"Split file not found at {split_file}")
        with open(split_file, 'r') as f:
            self.filenames = [l.strip() for l in f]

    def __len__(self):
        return len(self.filenames)

    def _maybe_resize(self, tensor, mode):
        # Resize tensor to TARGET_SIZE only if its current size differs.
        dims = tensor.shape[-2:]
        if dims == self.TARGET_SIZE:
            return tensor
        # ensure batch dim
        t = tensor.unsqueeze(0) if tensor.ndim == 3 else tensor
        resized = F.interpolate(
            t, size=self.TARGET_SIZE,
            mode=mode,
            align_corners=False if mode=='bilinear' else None
        )
        return resized[0]

    def __getitem__(self, idx):
        folder, frame_str, side = self.filenames[idx].split()
        frame_id = int(frame_str)
        # example folder: '2011_09_26_drive_0022_sync'
        drive_id = os.path.basename(folder)
        cam      = 'image_02' if side=='l' else 'image_03'
        rel_img  = os.path.join(folder, f"{cam}/data", f"{frame_id:010d}.jpg")

        # load 3 teacher maps
        teachers = []
        for td in self.teacher_dirs:
            pt_path = os.path.join(td, 'depth', rel_img)[:-4] + '.pt'
            if not os.path.exists(pt_path):
                raise FileNotFoundError(f"Teacher file not found: {pt_path}")
            d = torch.load(pt_path).float()
            if d.ndim == 2:
                d = d.unsqueeze(0)
            d = self._maybe_resize(d, mode='bilinear')
            
            teachers.append(d.clamp(0.0, 80.0))
            
        teachers = torch.cat(teachers, dim=0)  # (3,H,W)

        # load sparse GT
        gt_path = os.path.join(self.gt_root, drive_id, f"{frame_id:010d}.png")
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"GT file not found: {gt_path}")
        gt_arr = np.array(Image.open(gt_path)).astype(np.float32)
        gt_depth = torch.from_numpy(gt_arr / 256.0).float()
        gt_depth = self._maybe_resize(gt_depth.unsqueeze(0), mode='nearest').squeeze(0)
        gt_depth = gt_depth.clamp(0.0, 80.0)

        # mask valid pixels
        mask = (gt_arr > 0).astype(np.uint8)
        mask = torch.from_numpy(mask)
        mask = self._maybe_resize(mask.unsqueeze(0).float(), mode='nearest').squeeze(0).byte()

        sample = {
            'teachers': teachers,
            'gt':        gt_depth,
            'mask':      mask,
            'meta': {
                'drive': drive_id,
                'frame': f"{frame_id:010d}"
            }
        }

        if self.transform:
            img = Image.open(os.path.join(self.data_path, rel_img)).convert('RGB')
            sample['image'] = self.transform(img)

        return sample
