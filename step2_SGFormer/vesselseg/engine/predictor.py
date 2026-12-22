"""Full-image SGFormer inference. The model uses four structural feature groups to predict sigmoid probabilities."""

import numpy as np
import torch

from ..data.feature_loader import load_features, prepare_features


def _windows(array, size, out, step, height, width):
    """Create read-only sliding windows and extract batches, padding the final row and column with zeros as needed."""
    margin = (size - out) // 2
    h, w = array.shape[:2]
    padded = np.pad(array,
                    ((margin, margin + height - h), (margin, margin + width - w), (0, 0)))
    view = np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(0, 1))
    return np.moveaxis(view[::step, ::step], 2, -1)


def predict_tiles(model, inputs, out, views=1):
    """Optional D4 views of the same window. Undo flips before reversing the transpose."""
    if views not in (1, 4, 8):
        raise ValueError("views must be 1, 4, or 8")
    total = model(*inputs).sigmoid().reshape(-1,out,out)
    if views == 1:
        return total
    from ..data.cached import transform_square
    for i in range(1, views):
        code = tuple(bool(i & bit) for bit in (4, 2, 1))
        values = model(*transform_square(inputs,code)).sigmoid().reshape(-1,out,out)
        dims = [axis for axis,flag in enumerate(code[1:],1) if flag]
        if dims:
            values = values.flip(dims)
        if code[0]:
            values = values.transpose(1,2)
        total = total + values
    return total / views


@torch.inference_mode()
def predict_image(model, cfg, features, device):
    """Tile by output width by default. Average overlapping predictions when using a smaller stride."""
    model.eval()
    features = prepare_features(features, cfg["data"])
    patch, infer = cfg["patch"], cfg.get("inference", {})
    out = patch["out_size"]
    step = infer.get("step", out)
    batch = infer.get("batch_size", 1024)
    if not 1 <= step <= out or batch < 1:
        raise ValueError("Inference stride must be between 1 and out_size and batch_size must be positive")
    h, w = features["lambda1"].shape[:2]
    ny, nx = (1 + (max(0, length - out) + step - 1) // step for length in (h, w))
    height, width = (ny - 1) * step + out, (nx - 1) * step + out
    inputs_full = [
        (np.concatenate((features["lambda1"], features["lambda2"]), -1), patch["d_lambda"]),
        (np.concatenate((features["qx"], features["qy"]), -1), patch["d_q"])]
    windows = [_windows(a, size, out, step, height, width) for a, size in inputs_full]
    del inputs_full
    tiles = np.empty((ny * nx, out, out), dtype=np.float32)
    for start in range(0, ny * nx, batch):
        stop = min(start + batch, ny * nx)
        y, x = np.divmod(np.arange(start, stop), nx)
        inputs = [torch.from_numpy(np.ascontiguousarray(v[y, x])).to(device) for v in windows]
        tiles[start:stop] = predict_tiles(model, inputs, out, infer.get("views",1)).cpu().numpy()

    tiles = tiles.reshape(ny, nx, out, out)
    if step == out:
        prob = tiles.transpose(0, 2, 1, 3).reshape(height, width)
    else:
        prob = np.zeros((height, width), dtype=np.float32)
        counts = np.zeros_like(prob)
        for i, j in np.ndindex(out, out):
            prob[i:i + ny * step:step, j:j + nx * step:step] += tiles[:, :, i, j]
            counts[i:i + ny * step:step, j:j + nx * step:step] += 1
        prob /= counts
    return prob[:h, :w]


def predict_case(models, side, case_id, device):
    """Average floating-point probabilities from one or more v2 models, each with its own scales and windows."""
    if not models:
        raise ValueError("At least one v2 checkpoint is required")
    total = previous = None
    for model, cfg in models:
        sigmas = cfg["data"]["sigmas"]
        priors = cfg["data"]["prior_channels"]
        if previous != (sigmas, priors):
            features = load_features(side, case_id, sigmas, priors=priors)
            previous = sigmas, priors
        prob = predict_image(model, cfg, features, device)
        if total is None:
            total = np.zeros_like(prob, dtype=np.float64)
        total += prob
    return (total / len(models)).astype(np.float32)
