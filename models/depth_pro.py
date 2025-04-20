#!/usr/bin/env python
import torch
import numpy as np
from transformers import DepthProForDepthEstimation, AutoImageProcessor
from PIL import Image
import matplotlib.pyplot as plt
import logging
import os
import traceback

logger = logging.getLogger("DepthProTeacher")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)

class DepthPro:
    def __init__(self, model_checkpoint="apple/DepthPro-hf", device=None, debug=False):
        """
        Initialize the DepthPro teacher model for depth estimation.
        
        Args:
            model_checkpoint (str): Model checkpoint identifier.
            device (torch.device, optional): Device to run inference on. Auto-detects if not provided.
            debug (bool): Enable debug output.
        """
        self.debug = debug
        self.checkpoint = model_checkpoint
        
        # Load the processor (which handles preprocessing and post-processing)
        self.processor = AutoImageProcessor.from_pretrained(model_checkpoint)
        
        # Load the teacher model
        self.model = DepthProForDepthEstimation.from_pretrained(model_checkpoint)
        
        # Set device
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Loaded DepthPro model from {model_checkpoint} on {self.device}")

    def predict_depth(self, image: Image.Image, return_features=False, debug_output=False):
        """
        Process a single image and return the depth prediction (and optionally feature maps).
        
        Args:
            image (PIL.Image.Image): Input image.
            return_features (bool): If True, return hidden states as feature maps.
            debug_output (bool): If True, print debug statistics.
            
        Returns:
            dict: Contains:
                  - "depth": Predicted depth (tensor, still on device)
                  - "features": List of feature maps (if return_features is True)
                  - Optionally "fov" and "focal_length" if available.
        """
        try:
            # Preprocess the image using the processor.
            inputs = self.processor.preprocess(image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=return_features)
                
                # Post-process the raw outputs using the processor’s method.
                # The post_process_depth_estimation() expects a list with target sizes.
                target_sizes = [(image.height, image.width)]
                post_processed = self.processor.post_process_depth_estimation(outputs, target_sizes=target_sizes)
                # post_processed is a list (one dict per image); select the first.
                processed = post_processed[0]
                
                # Extract predicted depth from the post-processed outputs.
                predicted_depth = processed["predicted_depth"]  # tensor of shape (H, W)
                
                result = {"depth": predicted_depth}
                
                # Optionally include additional fields.
                if "field_of_view" in processed:
                    result["fov"] = processed["field_of_view"]
                if "focal_length" in processed:
                    result["focal_length"] = processed["focal_length"]
                
                # Optionally extract a simple version of the hidden states.
                if return_features and outputs.hidden_states is not None:
                    features = []
                    # For each hidden state tensor, compute the mean over the sequence dimension.
                    # (Note: Adjust this as needed based on the shape of your hidden states.)
                    for hs in outputs.hidden_states:
                        # Example: reduce sequence dimension (if tensor has shape (B, seq, hidden))
                        # Here we assume batch size = 1.
                        hs_mean = hs.mean(dim=1)
                        features.append(hs_mean.squeeze(0))  # shape: (hidden,)
                    result["features"] = features

                if debug_output:
                    logger.debug(
                        f"Depth stats: min={predicted_depth.min().item()}, "
                        f"max={predicted_depth.max().item()}, "
                        f"mean={predicted_depth.mean().item()}"
                    )
                return result
        except Exception as e:
            logger.error(f"Error in predict_depth: {str(e)}")
            logger.debug(traceback.format_exc())
            raise

    def predict_depth_batch(self, images: [Image.Image], return_features=False):
        """
        Process a batch of images and return predictions.
        
        Args:
            images (List[PIL.Image.Image]): List of input images.
            return_features (bool): Whether to return feature maps.
            
        Returns:
            list of dict: One dict per image as returned by predict_depth().
        """
        try:
            # Preprocess the batch.
            inputs = self.processor.preprocess(images, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=return_features)
                target_sizes = [(img.height, img.width) for img in images]
                post_processed = self.processor.post_process_depth_estimation(outputs, target_sizes=target_sizes)
            return post_processed
        except Exception as e:
            logger.error(f"Error in predict_depth_batch: {str(e)}")
            raise

    def visualize_depth(self, depth_tensor, save_path=None, show=True):
        """
        Visualize the depth map.
        
        Args:
            depth_tensor (torch.Tensor or np.ndarray): Predicted depth map.
            save_path (str): Path to save the visualization.
            show (bool): Whether to display the figure.
        """
        if isinstance(depth_tensor, torch.Tensor):
            depth = depth_tensor.cpu().detach().numpy()
        else:
            depth = depth_tensor
        plt.figure(figsize=(10, 10))
        plt.imshow(depth, cmap="plasma")
        plt.colorbar(label="Depth")
        plt.title("Depth Map")
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path)
        if show:
            plt.show()
        else:
            plt.close()
