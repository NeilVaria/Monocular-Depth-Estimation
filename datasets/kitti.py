import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2
from torchvision import transforms

class KittiEigenDataset(Dataset):
    def __init__(self, data_path, split='eigen_zhou', transform=None, pseudo_depth_dir=None):
        """
        KITTI Dataset for depth estimation using Monodepth2 splits.

        Args:
            data_path (str): Path to the KITTI dataset directory.
            split (str): 'eigen_zhou', 'eigen_full', etc.
            transform (callable, optional): Transform to be applied on the image sample.
            pseudo_depth_dir (str, optional): If provided, load teacher-generated depth maps from this directory.
        """
        self.data_path = data_path
        self.split = split
        self.transform = transform
        self.pseudo_depth_dir = pseudo_depth_dir
        
        # Find monodepth directory (assumed to be parent of data_path)
        monodepth_dir = os.path.dirname(os.path.dirname(__file__))
        splits_dir = os.path.join(monodepth_dir, "monodepth", "splits")
        
        # Load filenames from monodepth split
        split_file = os.path.join(splits_dir, split, "train_files.txt")
        if not os.path.exists(split_file):
            raise FileNotFoundError(f"Split file not found at {split_file}")
        
        with open(split_file, 'r') as f:
            self.filenames = [line.strip() for line in f.readlines()]
        
        # Image directory is the data_path
        self.image_dir = data_path
        
        # Default transform if none provided
        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                     std=[0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.filenames)
    
    def __getitem__(self, idx):
        # Parse the filename from monodepth format: folder frame_id side
        line = self.filenames[idx].split()
        folder = line[0]
        frame_id = int(line[1])
        side = line[2]
        
        # Convert side to camera ID (l->image_02, r->image_03)
        camera_id = "image_02" if side == "l" else "image_03"
        
        # Construct image path following KITTI raw data format
        img_path = os.path.join(
            self.data_path,
            folder,
            f"{camera_id}/data",
            f"{frame_id:010d}.jpg"
        )
        
        # Save the filename in a format that matches the directory structure for saving
        relative_path = os.path.join(
            folder,
            f"{camera_id}/data",
            f"{frame_id:010d}.jpg"
        )
        
        # Load the RGB image
        try:
            img = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            # Try PNG if JPG not found
            img_path_png = img_path.replace('.jpg', '.png')
            if os.path.exists(img_path_png):
                img = Image.open(img_path_png).convert('RGB')
            else:
                raise FileNotFoundError(f"Could not find image at {img_path} or {img_path_png}")
        
        # Process depth map: If pseudo depth directory is provided, load teacher-generated depth.
        if self.pseudo_depth_dir is not None:
            depth_path = os.path.join(self.pseudo_depth_dir, "depth", relative_path)
            features_path = os.path.join(self.pseudo_depth_dir, "features", 
                                        relative_path.split('.')[0] + ".npz")
            
            if os.path.exists(depth_path):
                depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32)
                depth = depth / 256.0  # Convert to meters
                depth = torch.from_numpy(depth).float()  # shape: (H, W)
                # Add a channel dimension and resize to fixed resolution (375x1242)
                depth = depth.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                depth = F.interpolate(depth, size=(375, 1242), mode='nearest')
                depth = depth.squeeze(0)  # now shape: (1, 375, 1242)
            else:
                depth = torch.zeros((1, img.height, img.width), dtype=torch.float)
                
            if os.path.exists(features_path):
                features = np.load(features_path)
                features_dict = {k: torch.from_numpy(v) for k, v in features.items()}
            else:
                features_dict = None
        else:
            # If no teacher pseudo-depth provided, create a dummy depth map resized to fixed resolution.
            depth = torch.zeros((1, 375, 1242), dtype=torch.float)
            features_dict = None
        
        # Apply image transforms
        if self.transform:
            img = self.transform(img)
        
        sample = {
            'image': img, 
            'depth': depth, 
            'filename': relative_path,
        }
        
        if features_dict is not None:
            sample['features'] = features_dict
        
        return sample