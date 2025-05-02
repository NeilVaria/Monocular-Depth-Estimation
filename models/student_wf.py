import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# --- Helper Decoder Block (MODIFIED) ---
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        # Conv block for the main path (applied AFTER upsampling)
        # Input features have in_channels
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            # Optional second conv in block
            # nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            # nn.BatchNorm2d(out_channels),
            # nn.ReLU(inplace=True)
        )
        # Conv block after concatenation
        # Takes concatenated features (out_channels from main path + skip_channels)
        self.conv_concat = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip_features):
        # Upsample x (from previous decoder stage)
        # Use interpolate directly to target size instead of scale_factor=2
        x = F.interpolate(x, size=skip_features.shape[-2:], mode='bilinear', align_corners=False)
        
        # Process the upsampled x 
        x = self.conv_block(x) # Now shape (B, out_channels, H_skip, W_skip)

        # Concatenate with skip connection features
        x = torch.cat([x, skip_features], dim=1) # Should have same H, W now

        # Process concatenated features
        x = self.conv_concat(x)
        return x

# --- StudentResNet50FeatKD Class (Modified DecoderBlock Instantiation) ---
class StudentResNet50FeatKD(nn.Module):
    """
    ResNet-50 student with Adapters for KD and a Decoder for depth prediction.
    Uses modified DecoderBlock to handle size mismatches.
    """
    k_teacher_channels = 8

    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=weights)

        self.stem = nn.Sequential(
            self.backbone.conv1,
            self.backbone.bn1,
            self.backbone.relu,
            self.backbone.maxpool
        )
        self.layer1 = self.backbone.layer1 # 256 channels out, H/4
        self.layer2 = self.backbone.layer2 # 512 channels out, H/8
        self.layer3 = self.backbone.layer3 # 1024 channels out, H/16
        self.layer4 = self.backbone.layer4 # 2048 channels out, H/32
        
        self.backbone.fc = nn.Identity()

        self.adapter1 = nn.Conv2d(256,  self.k_teacher_channels, kernel_size=1)
        self.adapter2 = nn.Conv2d(512,  self.k_teacher_channels, kernel_size=1)
        self.adapter3 = nn.Conv2d(1024, self.k_teacher_channels, kernel_size=1)
        self.adapter4 = nn.Conv2d(2048, self.k_teacher_channels, kernel_size=1)

        # --- Decoder ---
        # Choose decoder channel dimensions (can be tuned)
        dec4_ch = 1024 # Output channels from first decoder conv block
        dec3_ch = 512
        dec2_ch = 256
        dec1_ch = 128
        
        # Initial Conv block for features from layer4
        self.dec4_conv = nn.Sequential(
             nn.Conv2d(2048, dec4_ch, kernel_size=3, padding=1, bias=False),
             nn.BatchNorm2d(dec4_ch),
             nn.ReLU(inplace=True)
        ) 
        
        # Decoder blocks now take in_channels (from previous stage), skip_channels, out_channels
        self.dec3 = DecoderBlock(dec4_ch, 1024, dec3_ch) # Input from dec4_conv, skip from layer3
        self.dec2 = DecoderBlock(dec3_ch, 512,  dec2_ch) # Input from dec3, skip from layer2
        self.dec1 = DecoderBlock(dec2_ch, 256,  dec1_ch) # Input from dec2, skip from layer1
        
        # --- Final Depth Prediction Layer ---
        self.final_conv = nn.Conv2d(dec1_ch, 1, kernel_size=1)

    def forward(self, x, return_feats=False):
        input_size = x.shape[-2:] # H, W

        # --- Encoder ---
        x_stem = self.stem(x)         
        feat1_raw = self.layer1(x_stem)  # Skip connection 1 (H/4, 256)
        feat2_raw = self.layer2(feat1_raw) # Skip connection 2 (H/8, 512)
        feat3_raw = self.layer3(feat2_raw) # Skip connection 3 (H/16, 1024)
        feat4_raw = self.layer4(feat3_raw) # Input to decoder (H/32, 2048)

        # --- Decoder ---
        dec4_in = self.dec4_conv(feat4_raw)      # Process feat4 first -> (H/32, dec4_ch)
        dec3_out = self.dec3(dec4_in, feat3_raw) # Upsamples dec4_in to H/16, combines with feat3_raw -> (H/16, dec3_ch)
        dec2_out = self.dec2(dec3_out, feat2_raw)# Upsamples dec3_out to H/8, combines with feat2_raw -> (H/8, dec2_ch)
        dec1_out = self.dec1(dec2_out, feat1_raw)# Upsamples dec2_out to H/4, combines with feat1_raw -> (H/4, dec1_ch)
        
        # --- Final Depth Prediction ---
        depth_out_small = self.final_conv(dec1_out) # H/4, 1
        depth_pred = F.interpolate(depth_out_small, size=input_size, mode='bilinear', align_corners=False)
        # Optional: depth_pred = F.relu(depth_pred)

        if return_feats:
            feat1_adapted = self.adapter1(feat1_raw) 
            feat2_adapted = self.adapter2(feat2_raw) 
            feat3_adapted = self.adapter3(feat3_raw) 
            feat4_adapted = self.adapter4(feat4_raw) 
            
            feats = {
                'layer1': feat1_adapted,
                'layer2': feat2_adapted,
                'layer3': feat3_adapted,
                'layer4': feat4_adapted,
            }
            return depth_pred, feats
        else:
            return depth_pred