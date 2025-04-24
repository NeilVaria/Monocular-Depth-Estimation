import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class StudentResNet50FeatKD(nn.Module):
    """
    ResNet-50 student with feature-map knowledge distillation.

    - Uses a ResNet-50 backbone (without the final fc layer)
    - Predicts depth via a small 1-channel head
    - Exposes intermediate feature maps for KD
    """
    def __init__(self, pretrained=True):
        super().__init__()
        # Load ResNet-50 backbone
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        # Remove the final FC classifier
        self.backbone.fc = nn.Identity()

        # Depth head: take the last backbone feature (2048 channels) to 1-channel depth
        self.depth_head = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 1, kernel_size=1)
        )

    def forward(self, x, return_feats=False):
        # --- Stem ---
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        # --- Residual stages ---
        feat1 = self.backbone.layer1(x)  # (B,  256, H/4,  W/4)
        feat2 = self.backbone.layer2(feat1)  # (B,  512, H/8,  W/8)
        feat3 = self.backbone.layer3(feat2)  # (B, 1024, H/16, W/16)
        feat4 = self.backbone.layer4(feat3)  # (B, 2048, H/32, W/32)

        # --- Depth prediction head ---
        d = self.depth_head(feat4)             # (B,1,H/32,W/32)
        # Upsample back to input spatial size
        d = F.interpolate(d, size=feat1.shape[-2:], mode='bilinear', align_corners=False)
        d = F.interpolate(d, scale_factor=4,         mode='bilinear', align_corners=False)

        if return_feats:
            # Return both the depth and a dict of intermediate maps
            feats = {
                'layer1': feat1,
                'layer2': feat2,
                'layer3': feat3,
                'layer4': feat4,
            }
            return d, feats
        else:
            return d
