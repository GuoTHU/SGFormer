"""Step 1.5. Compute multiscale Hessian features from the Step 1.1 floating-point images and Step 1.3 heatmaps."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from jerman.config import cli, prepared_stems, read_json, write_json
from step1_1_preprocess import read_png, save_png


def separable_filter(value, kernel):
    """Factor the rank-one kernel as in MATLAB imfilter, then convolve columns and rows with zero padding."""
    row, col = np.unravel_index(np.abs(kernel).argmax(), kernel.shape)
    pivot = kernel[row, col]
    scale = np.sqrt(abs(pivot))
    ky = kernel[:, col] / scale
    kx = kernel[row, :] / scale * np.sign(pivot)

    # Near isotropy, small derivative differences can change orientation. Match the order of grouped operations in MATLAB.
    h, w = value.shape
    r = len(ky) // 2
    padded = np.pad(value, ((r, r), (0, 0)))
    tmp = np.zeros((h, w), dtype=np.float64)
    end = (h - 1) // 8 * 8
    for start in range(0, len(ky), 4):
        for offset in (0, 2, 1, 3):
            i = start + offset
            if end and i < len(ky):
                y = 2 * r - i
                cv2.scaleAdd(padded[y:y+end], ky[i], tmp[:end], dst=tmp[:end])
    # Process the final block of up to eight rows in scalar order.
    for y, weight in enumerate(ky[::-1]):
        tmp[end:] += padded[end+y:h+y] * weight
    padded = np.pad(tmp, ((0, 0), (r, r)))
    out = np.zeros_like(tmp)
    for x, weight in enumerate(kx[::-1]):
        cv2.scaleAdd(padded[:, x:x+w], weight, out, dst=out)
    return out


def hessian_features(value, heatmap, sigma):
    r = 3 * sigma
    y, x = np.mgrid[-r:r+1, -r:r+1].astype(np.float64)
    exp = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kxx = 1 / (2 * np.pi * sigma**4) * (x**2 / sigma**2 - 1) * exp
    kxy = 1 / (2 * np.pi * sigma**6) * (x * y) * exp
    xx, xy, yy = (separable_filter(value, k) * sigma**2 for k in (kxx, kxy, kxx.T))
    delta = np.sqrt((xx - yy)**2 + 4 * xy**2)
    low, high = (xx + yy - delta) / 2, (xx + yy + delta) / 2
    swap = np.abs(low) > np.abs(high)
    lambda1, lambda2 = np.where(swap, high, low), np.where(swap, low, high)

    # Match MATLAB by normalizing nonzero eigenvectors before selecting the axis by absolute eigenvalue.
    vx, vy = 2 * xy, yy - xx + delta
    norm = np.sqrt(vx**2 + vy**2)
    np.divide(vx, norm, out=vx, where=norm > 0)
    np.divide(vy, norm, out=vy, where=norm > 0)
    x, y = np.where(swap, vx, -vy), np.where(swap, vy, vx)
    return lambda1, lambda2, (x**2 - y**2) * heatmap, (2 * x * y) * heatmap


def run(group, cfg):
    n = cfg.get("hessian_features", {}).get("max_sigma", 9)
    if type(n) is not int or n < 1:
        raise ValueError("hessian_features.max_sigma must be a positive integer")
    stems = prepared_stems(group, cfg)
    for stem in stems:
        if not (group.cache / f"{stem}.npz").is_file():
            raise FileNotFoundError(f"Missing floating-point cache for {group.name}/{stem}. Run python step1_main.py --step 1 first")
        if not (group.heatmap / f"{stem}.png").is_file():
            raise FileNotFoundError(f"Missing heatmap for {group.name}/{stem}. Run python step1_main.py --step 3 first")

    root = group.features
    keys = ("Lambda1_all", "Lambda2_all", "Qx_All", "Qy_All")
    folders = [root / f"{key}_original_sigma1to{n}" for key in keys]
    images = root / "image_original"
    for folder in [*folders, images]:
        folder.mkdir(parents=True, exist_ok=True)

    def process(stem):
        name = f"{stem}.png"
        with np.load(group.cache / f"{stem}.npz", allow_pickle=False) as data:
            # Keep the Step 1.1 boundary extension to avoid computing second derivatives across black preview borders.
            value = data["view_direct"].astype(np.float64, copy=False)
            original = data["image"]  # Archive only. The original image is not used for feature extraction.
        if value.ndim != 2 or not np.isfinite(value).all():
            raise ValueError(f"Invalid view_direct for {stem}. Rerun Step 1.1")
        heat = read_png(group.heatmap / name)
        if heat.ndim != 2 or heat.shape != value.shape or heat.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"The heatmap for {name} must be an 8-bit or 16-bit grayscale PNG matching the original image size")
        heat = heat.astype(np.float64) / np.iinfo(heat.dtype).max

        arrays = [np.empty((*value.shape, n), dtype=np.float64) for _ in range(4)]
        for i in range(n):
            for out, layer in zip(arrays, hessian_features(value, heat, i + 1)):
                out[..., i] = layer
        for folder, data in zip(folders, arrays):
            np.save(folder / f"{stem}.npy", data, allow_pickle=False)
        save_png(images / name, original)

    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        list(pool.map(process, stems))
    record = read_json(group.cache / "config.json")
    write_json(root / "config.json", dict(max_sigma=n, images=stems, input_digest=record.get("input_digest")))
    print(f"{group.name} | {len(stems)} images -> {root}", flush=True)


if __name__ == "__main__":
    config, groups, _ = cli(__doc__)
    for dataset in groups:
        run(dataset, config)
