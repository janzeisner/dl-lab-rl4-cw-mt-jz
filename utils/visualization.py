import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

palette = np.array([
    [0, 0, 0],         # 0  - Black
    [255, 0, 0],       # 1  - Red
    [0, 255, 0],       # 2  - Green
    [0, 0, 255],       # 3  - Blue
    [255, 255, 0],     # 4  - Yellow 
    [255, 0, 255],     # 5  - Magenta
    [0, 255, 255],     # 6  - Cyan
    [255, 128, 0],     # 7  - Orange
    [128, 0, 255],     # 8  - Violet
    [0, 128, 128],     # 9  - Teal
    [255, 20, 147],    # 10 - Deep pink 
    [10, 30, 80]       # 11 - Navy
], dtype=np.uint8)


### Show an image with a label mask overlayed on top, using a distinct color palette for each label

def overlay_mask_on_image(image: Image.Image, mask: Image.Image, alpha: float = 0.4, ignore_zero: bool = True) -> Image.Image:
    """
    Overlays a label mask onto a background image with transparency.

    :param image: The original background PIL Image.
    :param mask: The grayscale mask PIL Image (same dimensions, values 0-11).
    :param alpha: Transparency of the mask overlay (0.0 = invisible, 1.0 = fully opaque).
    :param ignore_zero: If True, treats 0 as the background and keeps it completely transparent.
    """
    img_arr = np.array(image.convert("RGB"))
    mask_arr = np.array(mask.convert("L"))

    mask_arr = np.clip(mask_arr, 0, 11)
    color_mask = palette[mask_arr]

    if ignore_zero:
        overlay_pixels = mask_arr > 0
    else:
        overlay_pixels = np.ones_like(mask_arr, dtype=bool)

    blended_arr = img_arr.copy()
    blended_arr[overlay_pixels] = (
        img_arr[overlay_pixels] * (1 - alpha) +
        color_mask[overlay_pixels] * alpha
    ).astype(np.uint8)

    return Image.fromarray(blended_arr)

def overlay_mask_borders(image: Image.Image, mask: Image.Image) -> Image.Image:
    img_arr = np.array(image.convert("RGB"))
    mask_arr = np.array(mask.convert("L"))

    # Distinct color palette
    palette = np.array([[0,0,0], [230,25,75], [60,180,75], [255,225,25], [0,130,200],
                        [245,130,48], [145,30,180], [70,240,240], [240,50,230],
                        [210,245,60], [250,190,212], [0,128,128]], dtype=np.uint8)

    mask_arr = np.clip(mask_arr, 0, 11)
    color_mask = palette[mask_arr]

    edge_horiz = mask_arr != np.roll(mask_arr, 1, axis=1)
    edge_vert = mask_arr != np.roll(mask_arr, 1, axis=0)
    edges = (edge_horiz | edge_vert) & (mask_arr > 0)

    border_img = img_arr.copy()
    border_img[edges] = color_mask[edges]

    return Image.fromarray(border_img)




### Compare two images side-by-side with a legend for the labels

def show_with_legend(img1, img2, labels, filename=None, title1="Ground Truth", title2="Prediction"):
    plt_palette = palette / 255.0
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    if filename:
        fig.text(0.5, 0.02, f"Filename: {filename}", ha="center", va="bottom", fontsize=10)

    axes[0].imshow(img1); axes[0].axis("off"); axes[0].set_title(title1, fontweight='bold')
    axes[1].imshow(img2); axes[1].axis("off"); axes[1].set_title(title2, fontweight='bold')

    legend_handles = []
    
    if isinstance(labels, dict):
        for cid, name in labels.items():
            try:
                class_id = int(cid)
                if class_id == 0: continue 
                
                color = plt_palette[class_id]
                legend_handles.append(mpatches.Patch(color=color, label=name))
            except (ValueError, IndexError):
                continue

    axes[1].legend(handles=legend_handles, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=11)
    plt.tight_layout()
    plt.show()

def show_three_with_legend(img1, img2, img3, labels, filename=None, title1="Ground Truth", title2="Prediction", title3="Prediction 2"):
    plt_palette = palette / 255.
    fig, axes = plt.subplots(1, 3, figsize=(14, 6))
    
    if filename:
        fig.text(0.5, 0.02, f"Filename: {filename}", ha="center", va="bottom", fontsize=10)

    axes[0].imshow(img1); axes[0].axis("off"); axes[0].set_title(title1, fontweight='bold')
    axes[1].imshow(img2); axes[1].axis("off"); axes[1].set_title(title2, fontweight='bold')
    axes[2].imshow(img3); axes[2].axis("off"); axes[2].set_title(title3, fontweight='bold')

    legend_handles = []
    
    if isinstance(labels, dict):
        for cid, name in labels.items():
            try:
                class_id = int(cid)
                if class_id == 0: continue 
                
                color = plt_palette[class_id]
                legend_handles.append(mpatches.Patch(color=color, label=name))
            except (ValueError, IndexError):
                continue

    axes[2].legend(handles=legend_handles, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=11)
    plt.tight_layout()
    plt.show()

def show_one_with_legend(img1, labels, filename=None, title1="Ground Truth"):
    plt_palette = palette / 255.0
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    
    if filename:
        fig.text(0.5, 0.02, f"Filename: {filename}", ha="center", va="bottom", fontsize=10)

    ax.imshow(img1); ax.axis("off"); ax.set_title(title1, fontweight='bold')

    legend_handles = []
    
    if isinstance(labels, dict):
        for cid, name in labels.items():
            try:
                class_id = int(cid)
                if class_id == 0: continue 
                
                color = plt_palette[class_id]
                legend_handles.append(mpatches.Patch(color=color, label=name))
            except (ValueError, IndexError):
                continue

    ax.legend(handles=legend_handles, bbox_to_anchor=(1.05, 1), loc='upper right', fontsize=11)
    plt.tight_layout()
    plt.show()