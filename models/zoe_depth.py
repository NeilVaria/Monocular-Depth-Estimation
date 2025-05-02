# models/zoe_depth_teacher.py
#!/usr/bin/env python
import torch
from transformers import AutoImageProcessor, ZoeDepthForDepthEstimation # Correct Model Class
from PIL import Image
import numpy as np
import os
import logging
import traceback
from typing import List, Optional, Dict, Any, Tuple
import math

# Configure logging (adjust path as needed)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("zoe_depth_teacher_debug.log")
    ]
)
logger = logging.getLogger("ZoeDepthTeacher")

class ZoeDepthTeacher:
    def __init__(self, model_name="Intel/zoedepth-nyu-kitti", debug=False): # Default to specified model
        """
        Initialize the ZoeDepth teacher model using Hugging Face Transformers.
        Args:
            model_name (str): Hugging Face identifier (e.g., "Intel/zoedepth-kitti").
        """
        logger.info(f"Loading ZoeDepth model: {model_name}")
        # Use Auto classes, which will resolve to ZoeDepthImageProcessor and ZoeDepthForDepthEstimation
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = ZoeDepthForDepthEstimation.from_pretrained(model_name)
        self.debug = debug
        logger.info(f"Model loaded: {model_name}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Use float16 and put in eval mode (check if model supports it)
        try:
            self.model.half().eval()
            self.amp_enabled = True
            logger.info("Using float16 precision.")
        except Exception as e:
            logger.warning(f"Could not enable float16, using float32: {e}")
            self.model.float().eval()
            self.amp_enabled = False

        # Optional: Compile model (after precision setting)
        # Compilation might fail with some model structures or operations
        # try:
        #     self.model = torch.compile(
        #         self.model, backend="inductor", mode="reduce-overhead"
        #     )
        #     logger.info("Model compiled successfully.")
        # except Exception as e:
        #     logger.info(f"Model compilation failed or not supported: {e}")
        #     pass

        self.model.to(self.device)

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            print("✓ CUDA backend optimizations set")
        else:
            print("✓ CPU fallback – will be slow!")

    def _get_patch_size(self) -> int:
        """Attempts to infer patch size from the loaded model's config."""
        patch_size = 16 # Default for DPT/ViT backbones used by ZoeDepth
        try:
            # Try common locations for patch size in HF models wrapping ViTs/DPTs
            if hasattr(self.model, 'config') and hasattr(self.model.config, 'patch_size'):
                 patch_size = self.model.config.patch_size
                 logger.debug(f"Found patch_size in main config: {patch_size}")
            elif hasattr(self.model, 'dpt') and hasattr(self.model.dpt, 'config') and hasattr(self.model.dpt.config, 'patch_size'):
                 patch_size = self.model.dpt.config.patch_size # DPT backbone case
                 logger.debug(f"Found patch_size in dpt config: {patch_size}")
            elif hasattr(self.model, 'dpt') and hasattr(self.model.dpt,'embeddings') and hasattr(self.model.dpt.embeddings,'patch_embeddings') and hasattr(self.model.dpt.embeddings.patch_embeddings,'patch_size'):
                 patch_size = self.model.dpt.embeddings.patch_embeddings.patch_size[0] # DPT embeddings case
                 logger.debug(f"Found patch_size in dpt embeddings: {patch_size}")
            # Add checks for other potential backbone names (beit, vit) if needed
            else:
                 logger.warning(f"Could not reliably determine patch_size from known config locations, assuming {patch_size}.")
        except Exception as e:
            logger.warning(f"Error accessing patch_size, assuming {patch_size}: {e}")
        # Ensure it's an integer
        if isinstance(patch_size, (tuple, list)):
            patch_size = patch_size[0]
        return int(patch_size)


    def extract_spatial_feature_maps(self,
                                      pixel_values_shape: Tuple[int, int, int, int], # Use shape instead of full tensor
                                      hidden_states: Optional[Tuple[torch.Tensor]]
                                      ) -> List[torch.Tensor]:
        """
        Extracts spatial feature maps from the transformer's hidden states.
        Uses pixel_values_shape to calculate expected grid size.
        """
        if not hidden_states:
            logger.warning("Hidden states not provided or empty.")
            return []

        patch_size = self._get_patch_size()

        B, C, H, W = pixel_values_shape
        if H % patch_size != 0 or W % patch_size != 0:
             logger.warning(f"Processed image H={H}, W={W} might not be divisible by patch_size={patch_size}. Feature reshaping may fail.")

        patch_height = H // patch_size
        patch_width = W // patch_size
        expected_num_patches = patch_height * patch_width
        logger.debug(f"Input shape: {pixel_values_shape}, Patch Size: {patch_size}, Expected Grid: {patch_height}x{patch_width}={expected_num_patches}")

        spatial_feature_maps = []
        for i, hs in enumerate(hidden_states):
            if not isinstance(hs, torch.Tensor) or hs.ndim != 3:
                continue

            _B, L, D = hs.shape
            num_patches = L - 1 # Assuming CLS token

            logger.debug(f"Layer {i}: Hidden state shape: {_B}x{L}x{D}, num_patches={num_patches}")

            if num_patches == expected_num_patches: # Process only layers matching the grid size
                try:
                    hs_no_cls = hs[:, 1:, :]  # Shape: (B, num_patches, D)
                    feature_map_reshaped = hs_no_cls.view(B, patch_height, patch_width, D)
                    feature_map = feature_map_reshaped.permute(0, 3, 1, 2).contiguous() # (B, D, Hf, Wf)
                    spatial_feature_maps.append(feature_map)
                    logger.debug(f"  Successfully extracted feature map: {feature_map.shape}")
                except Exception as e:
                     logger.warning(f"Error reshaping hidden state {i} (Shape: {hs.shape}, Expected Grid: {patch_height}x{patch_width}, Patches: {num_patches}): {e}")
            # else: logger.debug(f"Skipping hidden_state {i}: num_patches {num_patches} != expected {expected_num_patches}")


        return spatial_feature_maps # List of (B, D, Hf, Wf) on device


    @torch.inference_mode()
    def predict_batch(self,
                      images: List[Image.Image],
                      return_features: bool = False,
                      target_channels: Optional[int] = None
                     ) -> Dict[str, Any]:
        """
        Process a list of PIL images, predict depth, and optionally extract/reduce features.
        Uses processor's post_process_depth_estimation for correct resizing.
        """
        # --- Prepare Inputs ---
        # Processor handles resizing, normalization, and potentially padding
        fixed_size = (1242, 364)  # e.g., ensure both dimensions are divisible by patch_size (if patch_size=14, for instance)
        
        # # Load and resize all images.
        images = [img.resize(fixed_size, Image.BILINEAR) if img.size != fixed_size else img for img in images] 
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        pixel_values = inputs.get('pixel_values') # More robust than direct key access
        if pixel_values is None:
            logger.error("Pixel values not found in processor output.")
            return {"depth": None, "features": []}

        # --- Inference ---
        # Use autocast for mixed precision if enabled
        with torch.amp.autocast(self.device.type, enabled=self.amp_enabled):
            # Pass all processor outputs to the model using **inputs
            # Request hidden states only if needed
            outputs = self.model(**inputs, output_hidden_states=return_features, return_dict=True)

        # --- Post-process Depth ---
        # The processor handles resizing back to original size and removing padding
        original_sizes_hw = [(img.height, img.width) for img in images] # List of (h, w) tuples


        # Standard processing without flip augmentation:
        post_processed_output = self.processor.post_process_depth_estimation(
            outputs=outputs,
            source_sizes=original_sizes_hw,
        )

        # Stack results (should be list of dicts, one per image)
        depth_prediction_list = [d["predicted_depth"] for d in post_processed_output]
        if not depth_prediction_list:
             logger.error("Post-processing did not return predicted depth.")
             return {"depth": None, "features": []}

        depth_prediction_stacked = torch.stack(depth_prediction_list, dim=0) # Shape (B, H_orig, W_orig)

        # Move to CPU and set dtype
        output_dtype = torch.float16 if self.amp_enabled else torch.float32
        depth_prediction_cpu = depth_prediction_stacked.cpu().to(output_dtype)


        # --- Get Features (if requested) ---
        processed_features_cpu = []
        if return_features:
            hidden_states = getattr(outputs, 'hidden_states', None)
            # Pass the shape of the processed pixel_values for grid calculation
            full_features = self.extract_spatial_feature_maps(pixel_values.shape, hidden_states)

            # Reduce channels if requested (same logic as before)
            if target_channels is not None and target_channels > 0 and full_features:
                 logger.info(f"Reducing features to {target_channels} channels.")
                 for i, fmap_layer in enumerate(full_features): # fmap_layer is (B, D, Hf, Wf) on device
                      B_f, D_f, Hf, Wf = fmap_layer.shape
                      fmap_processed = None

                      # Ensure B_f matches the batch size of the depth output
                      if B_f != depth_prediction_cpu.shape[0]:
                           logger.warning(f"Feature layer {i} batch size {B_f} doesn't match depth batch size {depth_prediction_cpu.shape[0]}. Skipping layer.")
                           continue

                      if D_f > target_channels and D_f % target_channels == 0:
                           num_chunks = target_channels
                           chunk_size = D_f // target_channels
                           try:
                               fmap_processed = fmap_layer.view(
                                   B_f, num_chunks, chunk_size, Hf, Wf
                               ).mean(dim=2)
                           except Exception as e:
                                logger.warning(f"Chunk averaging failed for layer {i} shape {fmap_layer.shape}: {e}. Using mean.")
                                fmap_processed = fmap_layer.mean(dim=1, keepdim=True)

                      elif D_f == target_channels:
                           fmap_processed = fmap_layer
                      else:
                           logger.warning(f"Layer {i} D={D_f} not divisible by target={target_channels}. Using mean.")
                           fmap_processed = fmap_layer.mean(dim=1, keepdim=True)

                      if fmap_processed is not None:
                           processed_features_cpu.append(fmap_processed.cpu().to(output_dtype))

            elif full_features: # No reduction requested
                 logger.info("Returning full features.")
                 # Ensure batch size consistency before converting
                 valid_full_features = []
                 for fmap in full_features:
                      if fmap.shape[0] == depth_prediction_cpu.shape[0]:
                           valid_full_features.append(fmap.cpu().to(output_dtype))
                      else:
                           logger.warning(f"Full feature layer shape {fmap.shape} batch size doesn't match depth batch size {depth_prediction_cpu.shape[0]}. Skipping layer.")
                 processed_features_cpu = valid_full_features


        return {"depth": depth_prediction_cpu, "features": processed_features_cpu}