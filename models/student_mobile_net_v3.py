import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights
from models.student_wf import DecoderBlock  # your existing decoder

class StudentMobileNetV3FeatKD(nn.Module):
    k_teacher_channels = 8

    def __init__(self, pretrained: bool = False):
        super().__init__()
        # 1) Load a pretrained MobileNetV3 Large backbone, keep only .features
        weights = torchvision.models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        backbone: nn.Sequential = mobilenet_v3_large(weights=weights).features

        self.backbone = backbone

        # 2) Decide which layers to tap as skip‐features:
        #    features[2] → H/4, features[4] → H/8, features[7] → H/16, features[15] → H/32
        self.skip_indices = [2, 4, 7, 15]
        c1 = backbone[self.skip_indices[0]].out_channels
        c2 = backbone[self.skip_indices[1]].out_channels
        c3 = backbone[self.skip_indices[2]].out_channels
        c4 = backbone[self.skip_indices[3]].out_channels

        # 3) KD adapters: project each skip to the teacher‐channel dimension
        self.adapter1 = nn.Conv2d(c1, self.k_teacher_channels, kernel_size=1)
        self.adapter2 = nn.Conv2d(c2, self.k_teacher_channels, kernel_size=1)
        self.adapter3 = nn.Conv2d(c3, self.k_teacher_channels, kernel_size=1)
        self.adapter4 = nn.Conv2d(c4, self.k_teacher_channels, kernel_size=1)

        # 4) Decoder channel widths (reuse your existing ResNet decoder sizes)
        dec4_ch = 1024
        dec3_ch = 512
        dec2_ch = 256
        dec1_ch = 128

        # Initial conv on the deepest feature
        self.dec4_conv = nn.Sequential(
            nn.Conv2d(c4, dec4_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dec4_ch),
            nn.ReLU(inplace=True),
        )
        # Three DecoderBlocks: upsample + conv → concat with skip → conv block
        self.dec3 = DecoderBlock(dec4_ch, c3, dec3_ch)
        self.dec2 = DecoderBlock(dec3_ch, c2, dec2_ch)
        self.dec1 = DecoderBlock(dec2_ch, c1, dec1_ch)

        # Final 1×1 conv to predict a single-channel depth
        self.final_conv = nn.Conv2d(dec1_ch, 1, kernel_size=1)

    def forward(self, x, return_feats: bool = False):
        # Run backbone and collect skip features
        skips = []
        out = x
        for i, layer in enumerate(self.backbone):
            out = layer(out)
            if i in self.skip_indices:
                skips.append(out)
        f1, f2, f3, f4 = skips

        # Decode: up → conv → merge
        d4 = self.dec4_conv(f4)
        d3 = self.dec3(d4, f3)
        d2 = self.dec2(d3, f2)
        d1 = self.dec1(d2, f1)
        out_small = self.final_conv(d1)
        depth_pred = F.interpolate(
            out_small,
            size=x.shape[-2:], mode='bilinear', align_corners=False
        )
        if return_feats:
            feats = {
                'layer1': self.adapter1(f1),
                'layer2': self.adapter2(f2),
                'layer3': self.adapter3(f3),
                'layer4': self.adapter4(f4),
            }
            return depth_pred, feats
        else:
            return depth_pred