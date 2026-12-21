"""Select the same student architecture for training and evaluation."""

import torch

STUDENTS = ("resnet50", "mobilenet_v3", "unet")


def build_student(name, *, pretrained=False):
    if name == "resnet50":
        from .resnet50 import StudentResNet50FeatKD

        return StudentResNet50FeatKD(pretrained=pretrained)
    if name == "mobilenet_v3":
        from .mobilenet_v3 import StudentMobileNetV3FeatKD

        return StudentMobileNetV3FeatKD(pretrained=pretrained)
    if name == "unet":
        from .unet import UnetFeatKD

        return UnetFeatKD(pretrained=pretrained)
    raise ValueError(f"Unknown student architecture {name}")


def load_student(name, checkpoint):
    model = build_student(name)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in state.items()})
    return model
