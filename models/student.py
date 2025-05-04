import torch.nn as nn
import torchvision.models as models


class StudentResNet50Depth(nn.Module):
    """
    ResNet-50 encoder (ImageNet weights) + 1x1 conv projection to one
    depth channel + bilinear upsampling to the input resolution.
    """
    def __init__(self):
        super().__init__()

        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        self.encoder = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,           
        )
        self.depth_head = nn.Conv2d(2048, 1, kernel_size=1)

        nn.init.kaiming_normal_(self.depth_head.weight, nonlinearity="relu")
        nn.init.constant_(self.depth_head.bias, 0.0)

    def forward(self, x):
        """
        Args:
            x (B,3,H,W) in [0,1] range (normalised by dataset transform)
        Returns:
            depth (B,1,H,W) – same spatial size as input
        """
        feat = self.encoder(x)                      
        lowres = self.depth_head(feat)               
        depth  = nn.functional.interpolate(
            lowres, size=x.shape[2:], mode="bilinear", align_corners=False
        )
        return depth
