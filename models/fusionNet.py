import torch
import torch.nn as nn
import torch.nn.functional as F

class FusionNet(nn.Module):
    """
    Simple 3-channel fusion CNN:
    - Input: (B,3,H,W) calibrated depth maps
    - Output: (B,1,H,W) fused depth
    """
    def __init__(self, in_channels=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64,          64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64,          32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32,           1, kernel_size=1)
        self.relu  = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        return self.conv4(x)


class MixtureOfExpertsFusionNet(nn.Module):
    """
    Gated fusion network (mixture of experts):
    - Learns per-pixel weights over the N experts + small residual.
    - in_channels specifies the number of expert depth channels.
    """
    def __init__(self, in_channels=3):
        super().__init__()
        self.num_experts = in_channels
        # shared feature extractor
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64,         64, kernel_size=3, padding=1), nn.ReLU(inplace=True)
        )
        # residual head
        self.res_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32,  1, kernel_size=1)
        )
        # gating head: outputs num_experts weights per pixel
        self.gate_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32,  self.num_experts, kernel_size=1)
        )

    def forward(self, x, calibrated_inputs=None):
        # x: (B,num_experts,H,W) input features
        # calibrated_inputs: (B,num_experts,H,W) depth values to fuse
        features = self.shared(x)
        # residual prediction
        delta = self.res_head(features).squeeze(1)  # -> (B,H,W)
        # gating weights
        logits = self.gate_head(features)           # -> (B,num_experts,H,W)
        weights = F.softmax(logits, dim=1)
        assert calibrated_inputs is not None, "Provide calibrated_inputs for fusion"
        # fuse per-pixel expert depths
        fused = (weights * calibrated_inputs).sum(dim=1)  # -> (B,H,W)
        return fused + delta
