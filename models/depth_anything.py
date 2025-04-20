#!/usr/bin/env python
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image
import numpy as np
import os
import logging
import time
import matplotlib.pyplot as plt
import traceback
from typing import List
import math

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("depth_anything_debug.log")
    ]
)
logger = logging.getLogger("DepthAnythingV2")

class DepthAnythingV2:
    def __init__(self, model_name="depth-anything/Depth-Anything-V2-Small-hf", debug=False):
        """
        Initialize the DepthAnythingV2 model.
        
        Args:
            model_name (str): Model identifier from HuggingFace Hub.
            debug (bool): If True, enable extra debug output.
        """
        self.processor = AutoImageProcessor.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name)
        self.debug = debug
        logger.info(f"Model loaded: {model_name}")
        
        # Check for GPU availability
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.eval()


        if self.device.type == "cuda":
            memory_before = torch.cuda.memory_allocated() / 1024**2

            self.amp_enabled = True
            if hasattr(torch.backends.cudnn, 'benchmark'):
                torch.backends.cudnn.benchmark = True

            self.model.to(self.device)
            memory_after = torch.cuda.memory_allocated() / 1024**2
            logger.info(f"Model loaded to GPU. Memory usage: {memory_after - memory_before:.2f} MB")
        else:
            self.model.to(self.device)
            logger.info("Model loaded to CPU")
    
    def extract_feature_maps(self, pixel_values: torch.Tensor) -> List[torch.Tensor]:
        """
        Extracts spatial feature maps from the transformer's hidden states.
        
        Args:
            pixel_values (torch.FloatTensor): Input batch of images (B, C, H, W).
        
        Returns:
            List[torch.Tensor]: A list of spatial feature maps, one for each hidden state, each of shape 
                (B, D, H_grid, W_grid), where H_grid and W_grid are computed from the image size and patch size.
        """
        # Run the forward pass with output_hidden_states enabled.
        outputs = self.model(pixel_values, output_hidden_states=True, return_dict=True)
        # Get the list of hidden states; each is assumed to have shape (B, L, D)
        hidden_states = outputs.hidden_states
        
        # Compute the patch grid dimensions from the input size and patch size.
        # Assume pixel_values shape is (B, C, H, W) and the model configuration has a patch_size attribute.
        B, C, H, W = pixel_values.shape
        patch_size = self.model.config.patch_size  # e.g., 16
        # Compute grid dimensions (make sure H and W are divisible by patch_size!)
        patch_height = H // patch_size
        patch_width = W // patch_size
        
        spatial_feature_maps = []
        for hs in hidden_states:
            # Assume hs has shape (B, L, D). The first token may be a special token (e.g., CLS) that we discard.
            hs = hs[:, 1:, :]  # Now shape: (B, L-1, D)
            B, L, D = hs.shape
            expected_tokens = patch_height * patch_width
            if expected_tokens != L:
                raise ValueError(
                    f"Expected sequence length ({expected_tokens}) does not match actual length ({L}). "
                    "Check input resolution or patch size."
                )
            # Reshape to (B, patch_height, patch_width, D)
            feature_map = hs.reshape(B, patch_height, patch_width, D)
            # Permute to (B, D, patch_height, patch_width)
            feature_map = feature_map.permute(0, 3, 1, 2).contiguous()
            spatial_feature_maps.append(feature_map)
        return spatial_feature_maps
    

    def predict_depth_batch(self, image_paths, return_features=True):
        """
        Process a list of image paths as a batch and return depth maps and, optionally, reconstructed feature maps.
        
        Args:
            image_paths (list): List of image file paths.
            return_features (bool): Whether to return intermediate features.
        
        Returns:
            dict: {
                "depth": Tensor of shape (B, H, W) on GPU,
                "features": List of tensors, each of shape (B, D, H_grid, W_grid) on GPU (if requested)
            }
        """
        # Define a fixed size (width, height) that is divisible by the patch size.
        fixed_size = (1242, 364)  # e.g., ensure both dimensions are divisible by patch_size (if patch_size=14, for instance)
        
        # Load and resize all images.
        images = [Image.open(path).convert("RGB").resize(fixed_size, Image.BILINEAR) for path in image_paths]        
        # Process images as a batch.
        inputs = self.processor(images=images, return_tensors="pt").to(self.device, non_blocking=True)
        
        with torch.no_grad():
            with torch.amp.autocast("cuda"):
                outputs = self.model(**inputs, output_hidden_states=return_features)
                predicted_depth = outputs.predicted_depth  # Shape: (B, H', W')
                
        # Interpolate predicted depth to the fixed resolution.
        target_size = fixed_size[::-1]  # (height, width)
        depth_prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=target_size,
            mode="bicubic",
            align_corners=False,
        ).squeeze(1)  # Shape: (B, H, W)
        
        if return_features:
            # Extract and reassemble feature maps from the hidden states.
            spatial_features = self.extract_feature_maps(inputs["pixel_values"])
        else:
            spatial_features = []
        
        return {"depth": depth_prediction, "features": spatial_features}

    
    def predict_depth(self, image_path, return_features=True, debug_output=False):
        """
        Predict depth map (and optionally intermediate features) for an input image.
        
        Args:
            image_path (str): Path to the input image.
            return_features (bool): Whether to return intermediate features.
            debug_output (bool): Whether to produce debug outputs.
            
        Returns:
            dict: Contains 'depth' as a tensor (on GPU) and, if requested, 'features' as a list of reconstructed feature maps.
        """
        logger.info(f"Processing image: {image_path}")
        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")
            
            start_time = time.time()
            image = Image.open(image_path).convert("RGB")
            logger.debug(f"Image loaded in {time.time() - start_time:.3f}s")
            
            start_time = time.time()
            # Process image and keep inputs on GPU; note: here we resize using the processor's default behavior.
            inputs = self.processor(images=image, return_tensors="pt").to(self.device, non_blocking=True)
            logger.debug(f"Image processed in {time.time() - start_time:.3f}s")
            
            start_time = time.time()
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=return_features)
                predicted_depth = outputs.predicted_depth
                raw_features = outputs.hidden_states if (return_features and hasattr(outputs, 'hidden_states')) else []
            logger.debug(f"Prediction completed in {time.time() - start_time:.3f}s")
            
            start_time = time.time()
            # Interpolate depth to the image's original size; here we assume the image has the same size as fixed_size.
            prediction = torch.nn.functional.interpolate(
                predicted_depth.unsqueeze(1),
                size=image.size[::-1],
                mode="bicubic",
                align_corners=False,
            )
            logger.debug(f"Interpolation completed in {time.time() - start_time:.3f}s")
            
            # Reassemble features using the fixed size; if using the original image size is desired, you may adjust accordingly.
            if return_features and raw_features:
                features = self.reassemble_hidden_states(raw_features, image.size[::-1])
            else:
                features = []
            
            result = {"depth": prediction.squeeze()}  # Remains on GPU.
            if return_features:
                result["features"] = features
            
            if debug_output:
                depth_stats = {
                    "min": prediction.min().item(),
                    "max": prediction.max().item(),
                    "mean": prediction.mean().item(),
                    "std": prediction.std().item()
                }
                logger.debug(f"Depth stats: {depth_stats}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error predicting depth for {image_path}: {str(e)}")
            logger.debug(traceback.format_exc())
            raise
    
    def visualize_depth(self, depth_map, save_path=None, show=True):
        """
        Visualize the depth map.
        
        Args:
            depth_map (torch.Tensor or np.ndarray): Depth map to visualize.
            save_path (str, optional): Where to save the visualization.
            show (bool): Whether to display the plot.
        """
        # If depth_map is a tensor, move it to CPU and convert to numpy.
        if isinstance(depth_map, torch.Tensor):
            depth_map = depth_map.cpu().numpy()
            
        plt.figure(figsize=(10, 10))
        plt.imshow(depth_map, cmap='plasma')
        plt.colorbar(label='Depth')
        plt.title('Depth Map')
        if save_path:
            plt.savefig(save_path)
        if show:
            plt.show()
        else:
            plt.close()


# # Example usage:
# if __name__ == "__main__":
#     teacher = DepthAnythingV2(debug=True)
#     result = teacher.predict_depth("your/image/path.jpg", return_features=True, debug_output=True)
#     depth_tensor = result["depth"]  # This tensor remains on GPU.
#     features = result.get("features", [])
#     # For visualization, move depth to CPU
#     teacher.visualize_depth(depth_tensor)
#     logger.info(f"Number of feature layers extracted: {len(features)}")
