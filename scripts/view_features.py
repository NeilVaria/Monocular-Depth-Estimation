import numpy as np
import matplotlib.pyplot as plt
import math

# Path to your saved feature file (.npz)
features_file = "scripts/0000000015 .npz"

# Load the saved features
features = np.load(features_file)

# Get a sorted list of keys (e.g., "layer_0", "layer_1", ...)
keys = sorted(features.files)

# Determine the grid layout for the montage
n_layers = len(keys)
cols = 4  # number of columns in the montage
rows = math.ceil(n_layers / cols)

# Create subplots
fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
axes = axes.flatten()

# Loop over each layer and add a subplot
for i, key in enumerate(keys):
    feat = features[key]  # Expected shape: (H, W) (2D representation)
    ax = axes[i]
    im = ax.imshow(feat, cmap="viridis")
    ax.set_title(key)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# Hide any extra subplots if there are any
for j in range(i + 1, len(axes)):
    axes[j].axis("off")

plt.tight_layout()
plt.show()
