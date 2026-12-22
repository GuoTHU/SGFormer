"""Patch sampling.

Sampling conventions
    Sample centers at 0, step, 2*step, ... and retain only centers inside the RoI.
    Center each window on its sample and pad with zeros outside the image.
    Extract the central out_size×out_size labels. Valid pixels lie inside both the image and RoI.
"""

import numpy as np


def crop_padded(arr: np.ndarray, cy: int, cx: int, size: int) -> np.ndarray:
    """Extract a size×size window centered at (cy, cx) with zero padding and arbitrary trailing channel dimensions."""
    half = size // 2
    y0, y1 = cy - half, cy + half + 1
    x0, x1 = cx - half, cx + half + 1
    h, w = arr.shape[:2]
    out = np.zeros((size, size) + arr.shape[2:], dtype=arr.dtype)
    sy0, sy1 = max(y0, 0), min(y1, h)
    sx0, sx1 = max(x0, 0), min(x1, w)
    if sy0 < sy1 and sx0 < sx1:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = arr[sy0:sy1, sx0:sx1]
    return out


def center_grid(mask: np.ndarray, step: int) -> np.ndarray:
    """Return center coordinates in the RoI as an (N, 2) array with one [cy, cx] pair per row."""
    h, w = mask.shape
    ys = np.arange(0, h, step)
    xs = np.arange(0, w, step)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    keep = mask[yy, xx]
    return np.stack([yy[keep], xx[keep]], axis=1)


def build_patch(case: dict, cy: int, cx: int, d_lambda: int, d_q: int, out_size: int):
    """Build one patch sample.

    Returns:
        x_lambda (d_lambda, d_lambda, Cλ) λ1 and λ2 features including context and priors
        x_q      (d_q, d_q, Cq) Qx and Qy features including context
        y        (out_size, out_size) float32 0/1
        valid    (out_size, out_size) bool, true inside both the image and RoI
    """
    f = case["features"]
    x_lambda = np.concatenate(
        [crop_padded(f["lambda1"], cy, cx, d_lambda),
         crop_padded(f["lambda2"], cy, cx, d_lambda)], axis=-1)
    x_q = np.concatenate(
        [crop_padded(f["qx"], cy, cx, d_q),
         crop_padded(f["qy"], cy, cx, d_q)], axis=-1)

    y = crop_padded(case["label"], cy, cx, out_size)
    # Zero padding the RoI already excludes off-image pixels and avoids allocating a full mask per patch.
    valid = crop_padded(case["mask"], cy, cx, out_size)
    return x_lambda, x_q, y, valid
