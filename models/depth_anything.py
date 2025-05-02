#!/usr/bin/env python
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image
import numpy as np
import os
import logging
# import time # Removed time
import matplotlib.pyplot as plt
import traceback
from typing import List, Optional, Dict, Any # Added Optional, Dict, Any
import math

# Configure logging (keep or remove as needed)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("depth_anything_debug.log")
    ]
)
logger = logging.getLogger("DepthAnythingV2")

class DepthAnythingV2:
    def __init__(self, model_name="depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf", debug=False):
        """
        Initialize the DepthAnythingV2 model.
        """
        self.processor = AutoImageProcessor.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name)
        self.debug = debug
        logger.info(f"Model loaded: {model_name}")
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Use float16 and put in eval mode
        self.model.half().eval() 

        # Optional: Compile model
        try:
            self.model = torch.compile(
                self.model, backend="inductor", mode="reduce-overhead"
            )
            logger.info("Model compiled successfully.")
        except Exception as e:
            logger.info(f"Model compilation failed or not supported: {e}")
            pass # Compilation is optional

        # Move model to device AFTER potential compilation
        self.model.to(self.device)

        if self.device.type == "cuda":
            # Optional: Enable CUDA backend optimizations
            torch.backends.cudnn.benchmark        = True
            torch.backends.cuda.matmul.allow_tf32 = True
            self.amp_enabled = True
            print("✓ CUDA fp16 enabled and backend optimizations set")
        else:
            self.amp_enabled = False
            print("✓ CPU fallback – will be slow!")

    
    def extract_feature_maps(self, pixel_values: torch.Tensor) -> List[torch.Tensor]:
        """
        Extracts spatial feature maps from the transformer's hidden states.
        
        Args:
            pixel_values (torch.FloatTensor): Input batch of images (B, C, H, W) on the correct device.
        
        Returns:
            List[torch.Tensor]: A list of spatial feature maps (on model's device), one for each 
                                hidden state, each of shape (B, D, H_grid, W_grid).
                                Returns empty list if hidden states are not available.
        """
        # Run the forward pass with output_hidden_states enabled.
        # Use autocast for mixed precision if enabled
        with torch.amp.autocast(self.device.type, enabled=self.amp_enabled):
            # Only get hidden states, not full output, maybe more efficient if model supports it?
            # Check if model forward signature allows direct hidden_states output request.
            # For now, assume standard forward call needed.
            outputs = self.model(pixel_values, output_hidden_states=True, return_dict=True) 
        
        hidden_states = getattr(outputs, 'hidden_states', None)
        if not hidden_states:
            logger.warning("Hidden states not found in model output.")
            return []

        # Get patch size from model config (should be reliable here)
        try:
             # Assuming backbone is accessible via model.model for DepthEstimation models
             # Or directly from config if stored there (depends on HF model structure)
             if hasattr(self.model, 'config') and hasattr(self.model.config, 'patch_size'):
                  patch_size = self.model.config.patch_size
             elif hasattr(self.model, 'model') and hasattr(self.model.model, 'config') and hasattr(self.model.model.config, 'patch_size'):
                  patch_size = self.model.model.config.patch_size # Common for ViT based backbones
             else:
                  # Try ViT-Base default if not found
                  logger.warning("Could not find patch_size in config, assuming 14 (common ViT-B).")
                  patch_size = 14 
        except AttributeError:
             logger.warning("Error accessing patch_size, assuming 14.")
             patch_size = 14

        B, C, H, W = pixel_values.shape
        patch_height = H // patch_size
        patch_width = W // patch_size
        expected_num_patches = patch_height * patch_width
        
        spatial_feature_maps = []
        for i, hs in enumerate(hidden_states):
            # Basic check for ViT-like hidden state
            if not isinstance(hs, torch.Tensor) or hs.ndim != 3:
                # logger.debug(f"Skipping hidden_state {i}: Not a 3D tensor.")
                continue
                
            _B, L, D = hs.shape
            num_patches = L - 1 # Assume CLS token

            # Check if number of patches matches calculation from input shape
            if num_patches != expected_num_patches:
                # logger.debug(f"Skipping hidden_state {i}: num_patches {num_patches} != expected {expected_num_patches}")
                continue # Skip layers that don't match expected grid size

            try:
                # Assume hs has shape (B, L, D). Drop CLS token.
                hs_no_cls = hs[:, 1:, :]  # Now shape: (B, num_patches, D)
                
                # Reshape to (B, patch_height, patch_width, D)
                feature_map_reshaped = hs_no_cls.reshape(B, patch_height, patch_width, D)
                
                # Permute to (B, D, patch_height, patch_width)
                feature_map = feature_map_reshaped.permute(0, 3, 1, 2).contiguous()
                spatial_feature_maps.append(feature_map)
            except Exception as e:
                 logger.warning(f"Error reshaping hidden state {i} (Shape: {hs.shape}, Expected Grid: {patch_height}x{patch_width}): {e}")

        return spatial_feature_maps # List of (B, D, Hf, Wf) on device


    @torch.inference_mode() 
    def predict_depth_batch(self, 
                            images: List[Image.Image], 
                            return_features: bool = False, 
                            target_channels: Optional[int] = None # <-- New argument
                            ) -> Dict[str, Any]:
        """
        Process a list of PIL images, predict depth, and optionally extract/reduce features.
        
        Args:
            images (List[Image.Image]): List of PIL images.
            return_features (bool): Whether to extract intermediate features.
            target_channels (Optional[int]): If specified and return_features is True, 
                                              reduce feature channels via chunk averaging.

        Returns:
            Dict[str, Any]: {
                "depth": Processed depth tensor (B, H_orig, W_orig) on CPU, float16.
                "features": List of processed feature tensors on CPU, float16.
                            Shape depends on target_channels:
                            - If None: List[(B, D, Hf, Wf)]
                            - If k: List[(B, k, Hf, Wf)] (chunk averaged)
                            - Empty list if return_features is False or fails.
            }
        """
        fixed_size = (1242, 364)  # e.g., ensure both dimensions are divisible by patch_size (if patch_size=14, for instance)
        
        # # Load and resize all images.
        images = [img.resize(fixed_size, Image.BILINEAR) if img.size != fixed_size else img for img in images]   
        # Use processor's default resizing etc.
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        pixel_values = inputs['pixel_values'] # Shape (B, C, H_proc, W_proc)

        # --- Get Depth Prediction ---
        # Use autocast for mixed precision if enabled
        with torch.amp.autocast(self.device.type, enabled=self.amp_enabled):
            outputs = self.model(pixel_values, output_hidden_states=False, return_dict=True) # Don't need hidden states here

        # Post-process depth
        # Note: DepthAnything processor expects raw outputs object
        original_sizes = [img.size[::-1] for img in images] # [(h, w), ...]
        post_processed_output = self.processor.post_process_depth_estimation(
            outputs, # Pass the outputs object
            target_sizes=original_sizes,
        )
        # Stack results and move to CPU as float16
        depth_prediction_cpu = torch.stack(
            [d["predicted_depth"] for d in post_processed_output],
            dim=0,
        ).cpu().half()

        # --- Get Features (if requested) ---
        processed_features_cpu = []
        if return_features:
            # Extract full features (B, D, Hf, Wf) on device
            full_features = self.extract_feature_maps(pixel_values) 

            # Reduce channels if requested
            if target_channels is not None and full_features:
                 logger.info(f"Reducing features to {target_channels} channels.")
                 for i, fmap_layer in enumerate(full_features): # fmap_layer is (B, D, Hf, Wf) on device
                      B, D, Hf, Wf = fmap_layer.shape
                      fmap_processed = None
                      
                      if D > target_channels and D % target_channels == 0:
                           num_chunks = target_channels
                           chunk_size = D // target_channels
                           try:
                               fmap_processed = fmap_layer.view(
                                   B, num_chunks, chunk_size, Hf, Wf
                               ).mean(dim=2) # Average over the chunk_size dim -> (B, k, Hf, Wf)
                           except Exception as e:
                                logger.warning(f"Could not perform chunk averaging for layer {i} shape {fmap_layer.shape}: {e}. Using mean.")
                                fmap_processed = fmap_layer.mean(dim=1, keepdim=True) # Fallback (B, 1, Hf, Wf)
                                
                      elif D == target_channels:
                           fmap_processed = fmap_layer # No reduction needed
                      else:
                           logger.warning(f"Layer {i} D={D} not divisible by target={target_channels}. Using mean.")
                           fmap_processed = fmap_layer.mean(dim=1, keepdim=True) # Fallback (B, 1, Hf, Wf)

                      if fmap_processed is not None:
                           processed_features_cpu.append(fmap_processed.cpu().half()) # Move to CPU/half

            elif full_features: # No reduction requested, return full features
                 logger.info("Returning full features.")
                 processed_features_cpu = [fmap.cpu().half() for fmap in full_features]
            # else: features list will remain empty if extraction failed


        return {"depth": depth_prediction_cpu, "features": processed_features_cpu}
