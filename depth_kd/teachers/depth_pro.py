import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class DepthProTeacher:
    """
    Wrapper around Apple's Depth Pro Hugging Face model to produce depth maps
    and reduced intermediate 24x24 feature maps.
    """

    def __init__(self, model_name="apple/DepthPro-hf", device: str | None = None):
        self.model_name = model_name
        self.processor = AutoImageProcessor.from_pretrained(model_name, use_fast=False)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                use_fov_model=False,
            )
            .to(self.device)
            .eval()
        )

    def extract_reduced_channel_features(
        self, hidden_states: tuple[torch.Tensor] | None, target_channels: int = 32
    ) -> list[torch.Tensor]:
        """
        Convert ViT hidden_states corresponding to L=577 (24x24 grid) into
        spatial feature maps with a reduced number of channels via chunk averaging.
        """
        reduced_feats_cpu = []

        if not hidden_states:
            return reduced_feats_cpu

        for i, hs in enumerate(hidden_states):
            if not isinstance(hs, torch.Tensor) or hs.ndim != 3:
                continue

            B, L, D = hs.shape
            num_patches = L - 1

            # --- STRATEGY: Process states matching the 24x24 grid (L=577) ---
            if num_patches == 576:
                ph = 24
                pw = 24

                hs_no_cls = hs[:, 1:, :]  # (B, 576, D)
                hs_reshaped = hs_no_cls.reshape(B, ph, pw, D)  # (B, 24, 24, D)
                fmap = hs_reshaped.permute(0, 3, 1, 2).contiguous()  # (B, D, 24, 24)

                if D > target_channels and D % target_channels == 0:
                    num_chunks = target_channels
                    chunk_size = D // target_channels
                    # Reshape to (B, num_chunks, chunk_size, H, W) and mean over chunk_size dim
                    fmap_reduced = fmap.view(B, num_chunks, chunk_size, ph, pw).mean(dim=2)
                    # Result shape: (B, target_channels, 24, 24)
                elif D == target_channels:
                    fmap_reduced = fmap  # No reduction needed
                else:
                    # Cannot perform chunk averaging if D is not divisible or smaller
                    # Fallback: Take first channels (or skip, or average all?)
                    print(
                        f"  Warning: Layer {i} D={D} not divisible by target={target_channels}. Taking mean instead."
                    )
                    fmap_reduced = fmap.mean(dim=1, keepdim=True)  # Fallback to 1 channel mean

                reduced_feats_cpu.append(fmap_reduced.cpu())  # Move reduced map to CPU

        return reduced_feats_cpu  # List of [(B, k, 24, 24), ...] tensors on CPU

    @torch.inference_mode()
    def predict_batch(
        self, images: list["Image.Image"]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        Runs a batch of PIL images through Depth Pro (head model).
        Returns depth maps and a list of reduced 24x24 feature maps.
        """
        inputs = self.processor(images=images, return_tensors="pt")
        inputs_on_device = {k: v.to(self.device) for k, v in inputs.items()}
        # We don't strictly need input_shape for L=577 check, but keep if useful elsewhere
        # processed_input_shape = inputs_on_device["pixel_values"].shape[-2:]

        with torch.amp.autocast(self.device.type, enabled=(self.model.dtype == torch.float16)):
            outputs = self.model(**inputs_on_device, output_hidden_states=True)

        # --- Get Depth ---
        target_sizes = [img.size[::-1] for img in images]
        results = self.processor.post_process_depth_estimation(outputs, target_sizes=target_sizes)
        depths = [r["predicted_depth"].cpu() for r in results]

        feats = self.extract_reduced_channel_features(outputs.hidden_states)

        return depths, feats
