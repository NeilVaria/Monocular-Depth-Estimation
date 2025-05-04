#!/usr/bin/env python3
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Circle

# Parameters for omission, shading, etc.
NumDots = 3       # how many dots when omitting
NumMax = 8        # max boxes to draw before omitting
Light = 0.85
Medium = 0.6
Dark = 0.3
Black = 0.0

def add_layer_with_omission(patches, colors, size, num, num_max, num_dots,
                            top_left, loc_diff):
    """
    Draw a vertical stack of `num` boxes of dimension `size`,
    but if num>num_max, show only num_max boxes with num_dots circles in the gap.
    """
    tl = np.array(top_left)
    diff = np.array(loc_diff)
    start = tl - np.array([0, size[0]])
    show = min(num, num_max)
    # place dots in the omitted region
    omit_start = (show - num_dots)//2
    omit_end   = show - omit_start
    for i in range(show):
        pos = start + i*diff
        if num>num_max and omit_start < i < omit_end:
            patches.append(
                Circle(pos + np.array(size)/2, radius=0.5)
            )
            colors.append(Black)
        else:
            patches.append(
                Rectangle(pos, size[1], size[0])
            )
            colors.append(Medium if i%2 else Light)

def label(ax, xy, text, dy=-5):
    ax.text(xy[0], xy[1]+dy, text,
            ha='center', va='top', fontsize=8,
            family='sans-serif')

if __name__ == "__main__":
    # Define each “stage” of the network
    # (spatial size, #channels, label)
    stages = [
        ((224,224),  3,    "Input\n3 @ 224×224"),
        ((112,112), 64,   "Conv1\n64 @ 112×112"),
        ((56,56),  256,  "Layer1\n256 @ 56×56"),
        ((28,28),  512,  "Layer2\n512 @ 28×28"),
        ((14,14), 1024,  "Layer3\n1024 @ 14×14"),
        ((7,7),   2048,  "Layer4\n2048 @ 7×7"),
        ((7,7),     1,    "DepthHead\n1 @ 7×7"),
        ((224,224),1,    "Output\n1 @ 224×224"),
    ]

    # horizontal spacing
    x_offsets = np.cumsum([0] + [60]* (len(stages)-1))
    top_lefts = [(x, 50) for x in x_offsets]
    loc_diffs = [(0, - (stg[0][0] + 5)) for stg in stages]
    sizes     = [ (stg[0][0]/8, stg[0][1]/8) for stg in stages ]  
    # Here size roughly proportional; tweak the divisor (8) to taste.
    
    patches, colors = [], []

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.axis('off')

    # Draw each stage as an omitted stack
    for i, (size, num_ch, lbl) in enumerate(stages):
        # we only draw at most NumMax boxes for heavy layers
        # and NumDots dots to indicate omission
        num = num_ch
        add_layer_with_omission(
            patches, colors,
            size=sizes[i],
            num=num, num_max=NumMax, num_dots=NumDots,
            top_left=top_lefts[i],
            loc_diff=loc_diffs[i]
        )
        # add the text label
        label(ax, top_lefts[i], lbl)

    # Draw arrows connecting the center of each stage
    for i in range(len(stages)-1):
        x0 = top_lefts[i][0] + sizes[i][1]/2
        y0 = top_lefts[i][1] - sizes[i][0]/2
        x1 = top_lefts[i+1][0] + sizes[i+1][1]/2
        y1 = top_lefts[i+1][1] - sizes[i+1][0]/2
        line = Line2D([x0, x1], [y0, y1], linewidth=1, color='k', 
                      marker='>', markevery=[1], markersize=4)
        patches.append(line)
        colors.append(None)

    # Add all patches/lines to axes
    for p, c in zip(patches, colors):
        if isinstance(p, (Rectangle, Circle)):
            p.set_facecolor((c, c, c))
            p.set_edgecolor((Black,Black,Black))
            ax.add_patch(p)
        else:
            ax.add_line(p)

    plt.tight_layout()
    plt.show()
    # Save the figure to a file
    fig.savefig("network_diagram.png", dpi=300, bbox_inches='tight')
