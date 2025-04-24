import torch
from transformers import DepthProImageProcessorFast, DepthProForDepthEstimation

class DepthProTeacher:
    """
    Wrapper around Apple's Depth Pro Hugging Face model to produce depth maps
    and averaged feature maps.
    """
    def __init__(self, model_name="apple/DepthPro-hf", device=None):
        self.processor = DepthProImageProcessorFast.from_pretrained(model_name)
        self.model = DepthProForDepthEstimation.from_pretrained(model_name)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model.to(self.device).eval()

    def extract_avg_features(self, hidden_states, pixel_values):
        """
        Convert hidden_states into spatial feature maps and average over channels.
        hidden_states: tuple of tensors (B, L, D) for each layer
        pixel_values: tensor (B, C, H, W) to infer spatial grid size
        Returns: list of tensors [(B, Hf, Wf), ...]
        """
        B, C, H, W = pixel_values.shape
        patch_size = self.model.config.patch_size
        ph = H // patch_size
        pw = W // patch_size
        avg_feats = []
        for hs in hidden_states:
            # drop cls token
            hs = hs[:, 1:, :]                 # (B, L-1, D)
            # reshape to (B, ph, pw, D)
            hs = hs.reshape(B, ph, pw, -1)
            # permute to (B, D, ph, pw)
            fmap = hs.permute(0, 3, 1, 2).contiguous()
            # average over channels → (B, ph, pw)
            avg = fmap.mean(dim=1)
            avg_feats.append(avg)
        return avg_feats

    def predict_batch(self, images):
        """
        Run a batch of PIL images through Depth Pro.
        Returns:
            depths: list of depth tensors (B, H, W) in meters
            feats:  list of avg feature tensors per layer [(B, Hf, Wf), ...]
        """
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs.to(self.device), output_hidden_states=True)
        # post-process depth
        results = self.processor.post_process_depth_estimation(
            outputs,
            target_sizes=[img.size[::-1] for img in images]
        )
        depths = [r["predicted_depth"].cpu() for r in results]
        # extract averaged features
        feats = self.extract_avg_features(outputs.hidden_states, pixel_values)
        return depths, feats
