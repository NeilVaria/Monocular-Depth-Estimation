"""Run a small FusionNet training step on CUDA without data or model downloads."""

import torch

from depth_kd.fusion import FusionNet


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check the active environment and GPU driver.")

    major, minor = torch.cuda.get_device_capability()
    print(f"{torch.cuda.get_device_name()} (sm_{major}{minor})")
    print(f"PyTorch {torch.__version__} with CUDA {torch.version.cuda}")
    if major == 12 and "sm_120" not in torch.cuda.get_arch_list():
        raise SystemExit(
            "Install a PyTorch build with sm_120 support. See the GPU setup in README.md."
        )

    model = FusionNet(in_channels=3).cuda()
    inputs = torch.rand(2, 3, 64, 128, device="cuda")
    with torch.autocast("cuda"):
        output = model(inputs, inputs)
        loss = output.float().square().mean()
    loss.backward()
    if not all(torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError("FusionNet produced non-finite gradients")
    torch.cuda.synchronize()
    print("FusionNet mixed-precision forward and backward passes succeeded.")


if __name__ == "__main__":
    main()
