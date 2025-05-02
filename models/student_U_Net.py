import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

class UnetFeatKD(nn.Module):
    """
    U-Net with pretrained encoder (ImageNet) and feature adapters for KD.
    Args:
        encoder_name: name of the encoder backbone ')
        teacher_channels: number of channels in teacher feature maps
    """
    def __init__(self,
                 encoder_name: str = 'resnext50_32x4d',
                 teacher_channels: int = 8):
        super().__init__()
        # Load a pretrained U-Net from segmentation_models_pytorch
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights='imagenet',
            in_channels=3,        # RGB input
            classes=1,             # single-channel depth output
            decoder_attention_type=None
        )
        # Encoder out_channels for skip connections
        enc_channels = self.unet.encoder.out_channels  # e.g. [64, 128, 256, 512]
        # Build 1×1 adapters for each skip level
        self.adapters = nn.ModuleList([
            nn.Conv2d(ch, teacher_channels, kernel_size=1, bias=False)
            for ch in enc_channels[:-1]  # skip the final bottleneck
        ])

    def forward(self, x, return_feats=False):
        # grab the skips
        encoder_features = self.unet.encoder(x)     # this is a list
        # feed them into the decoder *as one list*
        decoder_out = self.unet.decoder(encoder_features)
        out = self.unet.segmentation_head(decoder_out)

        if not return_feats:
            return out

        # adapt the first four skips for KD
        feats = {f'layer{i+1}': adapter(fmap)
                 for i,(adapter,fmap) in
                   enumerate(zip(self.adapters,
                                 encoder_features[:-1]))}
        return out, feats