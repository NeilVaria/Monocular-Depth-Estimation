import torch
import math
# *** Use AutoModelForDepthEstimation again ***
from transformers import AutoImageProcessor, AutoModelForDepthEstimation 
from typing import List, Tuple, Optional
# from PIL import Image # Assuming PIL is imported elsewhere

class DepthProTeacher:
    """
    Wrapper around Apple's Depth Pro Hugging Face model to produce depth maps
    and FULL intermediate 24x24 feature maps (all channels).
    """
    def __init__(self, model_name="apple/DepthPro-hf", device: Optional[str] = None):
        self.model_name = model_name
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        
        # *** Load DepthProForDepthEstimation ***
        self.model = AutoModelForDepthEstimation.from_pretrained( # <-- Use head model
            model_name, 
            torch_dtype=torch.float16,
            use_fov_model=False # Keep disabled unless FOV needed
        ) 
        
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        self.model.to(self.device).eval()
        
        # Determine patch size (useful for understanding grid calc, even if not used directly)
        try:
             self.patch_size = self.model.config.patch_model_config.patch_size 
        except AttributeError:
             self.patch_size = 16 # Fallback based on prior observation
             # Optionally log warning

        # Optional compilation
        # try:
        #     self.model = torch.compile(self.model, backend="inductor", mode="reduce-overhead")
        # except Exception:
        #     pass 


    def extract_reduced_channel_features(self, 
                                        hidden_states: Optional[Tuple[torch.Tensor]], 
                                        target_channels: int = 32 
                                        ) -> List[torch.Tensor]:
        """
        Convert ViT hidden_states corresponding to L=577 (24x24 grid) into 
        spatial feature maps with a reduced number of channels via chunk averaging.
        """
        reduced_feats_cpu = [] # <-- Changed variable name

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
                 
                 try:
                     hs_no_cls = hs[:, 1:, :]  # (B, 576, D)
                     hs_reshaped = hs_no_cls.reshape(B, ph, pw, D) # (B, 24, 24, D)
                     fmap = hs_reshaped.permute(0, 3, 1, 2).contiguous() # (B, D, 24, 24)
                     
                     # *** Reduce Channels by Averaging Chunks ***
                     if D > target_channels and D % target_channels == 0:
                         num_chunks = target_channels
                         chunk_size = D // target_channels
                         # Reshape to (B, num_chunks, chunk_size, H, W) and mean over chunk_size dim
                         fmap_reduced = fmap.view(B, num_chunks, chunk_size, ph, pw).mean(dim=2)
                         # Result shape: (B, target_channels, 24, 24)
                     elif D == target_channels:
                          fmap_reduced = fmap # No reduction needed
                     else:
                          # Cannot perform chunk averaging if D is not divisible or smaller
                          # Fallback: Take first channels (or skip, or average all?)
                          print(f"  Warning: Layer {i} D={D} not divisible by target={target_channels}. Taking mean instead.")
                          fmap_reduced = fmap.mean(dim=1, keepdim=True) # Fallback to 1 channel mean
                                             
                     reduced_feats_cpu.append(fmap_reduced.cpu()) # Move reduced map to CPU

                 except Exception as e:
                     # Optionally log errors
                     pass 
            # else: 
            #     pass # Skip other states silently
                
        return reduced_feats_cpu # List of [(B, k, 24, 24), ...] tensors on CPU


    @torch.inference_mode() 
    def predict_batch(self, images: List["Image.Image"]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Runs a batch of PIL images through Depth Pro (head model).
        Returns depth maps and a list of FULL 24x24 feature maps (all channels).
        """
        inputs = self.processor(images=images, return_tensors="pt")
        inputs_on_device = {k: v.to(self.device) for k, v in inputs.items()}
        # We don't strictly need input_shape for L=577 check, but keep if useful elsewhere
        # processed_input_shape = inputs_on_device["pixel_values"].shape[-2:] 

        with torch.amp.autocast(self.device.type, enabled=(self.model.dtype == torch.float16)):
            # *** Call HEAD model forward ***
            outputs = self.model(**inputs_on_device, output_hidden_states=True)
            
        # --- Get Depth ---
        target_sizes = [img.size[::-1] for img in images] 
        results = self.processor.post_process_depth_estimation(
            outputs,
            target_sizes=target_sizes
        )
        depths = [r["predicted_depth"].cpu() for r in results] 

        feats = self.extract_reduced_channel_features(outputs.hidden_states) 
            
        return depths, feats 