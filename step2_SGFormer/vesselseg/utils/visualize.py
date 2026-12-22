"""Show the original image, probabilities, binary prediction, and ground truth in a four-panel figure."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Support saving figures without a display.
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def save_gray_image(prob: np.ndarray, save_path: str | Path):
    """Save probabilities as an 8-bit grayscale PNG at the original resolution without borders."""
    u8 = np.clip(np.asarray(prob) * 255.0, 0, 255).round().astype(np.uint8)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8).save(save_path)


def save_binary_image(pred: np.ndarray, save_path: str | Path):
    """Save the binary prediction as a 0/255 grayscale PNG at the original resolution."""
    u8 = (np.asarray(pred) > 0).astype(np.uint8) * 255
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8).save(save_path)


def save_segmentation_panel(
    image: np.ndarray,
    prob: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    save_path: str | Path,
    case_id: str = "",
    threshold: float = 0.5,
):
    """Save a 1×4 panel with the image, probabilities, thresholded prediction, and ground truth.

    Args:
        image: Original (H, W) uint8 or float image.
        prob: (H, W) probability map in [0, 1].
        pred: (H, W) binary prediction. If None, apply threshold to prob.
        gt: (H, W) binary ground truth.
        save_path: Output PNG path. Create parent directories as needed.
    """
    if pred is None:
        pred = (prob >= threshold).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    panels = [
        (image, "gray", f"image {case_id}"),
        (prob, "gray", "probability"),
        (pred, "gray", f"pred (t={threshold:g})"),
        (gt, "gray", "ground truth"),
    ]
    for ax, (arr, cmap, title) in zip(axes, panels):
        im = ax.imshow(arr, cmap=cmap, vmin=0, vmax=1 if arr.dtype != np.uint8 else None)
        ax.set_title(title)
        ax.axis("off")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
