"""Step 1.1. Detect the modality and prepare grayscale, exposure, field of view, and filtered views."""
from concurrent.futures import ThreadPoolExecutor
import math

import cv2
import numpy as np
from scipy import ndimage as ndi

from jerman.config import cli, write_json
from jerman.inputs import input_digest, input_pairs


def read_png(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def read_gray(path):
    image = read_png(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def stems_for(dataset):
    return list(input_pairs(dataset))


def read_input(dataset, stem, pairs=None):
    image_path, mask_path = (pairs if pairs is not None else input_pairs(dataset))[stem]
    image = read_png(image_path)
    roi = np.ones(image.shape[:2], dtype=bool) if mask_path is None else read_gray(mask_path) > 0
    if image.shape[:2] != roi.shape or min(roi.shape) < 2 or not roi.any():
        raise ValueError(f"Check the image and RoI for {stem}. They must match in size, be at least 2 by 2, and have a nonempty RoI")
    return image, roi


def save_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    encoded.tofile(path)


def overview(tiles, path):
    tiles = list(tiles)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 5)
    save_png(path, np.vstack([np.hstack(tiles[i:i+5]) for i in range(0, len(tiles), 5)]))


def make_tile(gray, stem, *, size=300, box=(88, 25), origin=(5, 19), font=.55):
    if gray.dtype != np.uint8:
        gray = np.rint(gray*255).astype(np.uint8)
    tile = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), box, 0, -1)
    cv2.putText(tile, stem, origin, 0, font, 255, 1, cv2.LINE_AA)
    return tile


def trim_frame(image, roi):
    """Remove only uniformly dark rows or columns along the edge of the field of view."""
    x, y, w, h = cv2.boundingRect(roi.astype(np.uint8))
    valid = roi.copy()
    mask = valid[y:y+h, x:x+w]
    if roi.all() or not mask.all() or min(w, h) < 64:
        return valid
    patch = image[y:y+h, x:x+w]
    for side, keep in ((patch, mask), (patch[::-1], mask[::-1]),
                       (patch.T, mask.T), (patch.T[::-1], mask.T[::-1])):
        profile = np.median(side[:24], axis=1)
        ref = np.median(profile[16:])
        dark = np.flatnonzero(profile[:16] < 0.74 * ref)
        if dark.size and dark[0] <= 2:
            keep[:dark[-1]+2] = False
    return valid


def preprocess(image, roi, *, percentile=1., floor_factor=.9):
    """Clip positive RoI values at the chosen percentile, min-max normalize, then extend the nearest valid pixels."""
    roi = np.asarray(roi, dtype=bool)
    if image.ndim != 2 or image.shape != roi.shape or min(roi.shape) < 2 or not roi.any():
        raise ValueError("Image and RoI must be 2D arrays of equal size with a nonempty RoI")
    image = image.astype(np.float32)
    if not np.isfinite(image[roi]).all():
        raise ValueError("The RoI contains NaN or infinite values")
    positive = image[roi & (image > 0)]
    floor = floor_factor * np.percentile(positive, percentile, method="hazen") if positive.size else 0.
    np.maximum(image, floor, out=image)
    values = image[roi]
    image -= values.min()
    span = np.ptp(values)
    if span > 0:
        image /= span
    valid = trim_frame(image, roi)
    if not valid.all():
        indices = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        image = image[tuple(indices)]
    return image, valid


def gaussian(image, sigma):
    k = 2 * math.ceil(3 * sigma) + 1
    return cv2.GaussianBlur(image, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)


def disk(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def modality(image, roi=None):
    """Fundus images have distinct RGB channels. Angiograms are grayscale or use three identical channels."""
    if image.ndim == 3:
        chroma = np.ptp(image[:, :, :3], axis=2)
        if np.median(chroma if roi is None else chroma[roi]) > 0:
            return "fundus"
    return "angiography"


def field_mask(roi):
    """Exclude the dark inner rim of the circular field only during filtering. Keep the original RoI for scoring."""
    _, _, w, h = cv2.boundingRect(roi.astype(np.uint8))
    if w * h == roi.sum() or min(w, h) < 64:
        return roi
    inner = cv2.erode(roi.astype(np.uint8), disk(11)) > 0
    return inner if inner.any() else roi


def normalized(x, valid):
    values = x[valid]
    return (x - values.min()) / max(np.ptp(values), 1e-6)


def views(image, valid, fundus):
    """Apply the same Jerman kernel to each view. Use the original image for geometric corrections."""
    yield "direct", image
    if fundus:
        # Close dark troughs, open bright spots, then normalize contrast against the local background.
        element = disk(17)
        flat = cv2.morphologyEx(gaussian(image, .6), cv2.MORPH_CLOSE, element)
        bg = gaussian(cv2.morphologyEx(flat, cv2.MORPH_OPEN, element), 4)
        yield "illumination", normalized((image - bg) / (bg + .2), valid)
        return

    # Ribs, the diaphragm, and exposure variations produce different background patterns in angiograms.
    smooth = gaussian(image, .7)
    upper = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, disk(25))
    yield "blackhat", normalized(image - gaussian(upper, 2), valid)
    bg = gaussian(image, 10)
    for _ in range(3):
        weights = np.clip(1 + 10 * (smooth - bg), .025, 1) * valid
        bg = gaussian(image * weights, 9) / np.maximum(gaussian(weights, 9), 1e-6)
    yield "background", normalized(image - bg, valid)
    yield "log", np.log1p(2 * image) / np.float32(math.log(3))
    yield "bilateral", cv2.bilateralFilter(image, 7, .055, 2.2)


def standardize_exposure(gray, roi, exposure_median=.5):
    """Map median intensity in the original field to the target using a power transform. Float images use [0, 1]."""
    levels = np.iinfo(gray.dtype).max if np.issubdtype(gray.dtype, np.integer) else 1.
    midpoint = float(np.median(gray[roi])) / levels
    if not 0 < midpoint < 1:
        return gray
    power = np.float32(np.log(exposure_median) / np.log(midpoint))
    return np.clip(gray.astype(np.float32) / float(levels), 0., 1.) ** power


def prepare(image, roi, profile="auto", *, exposure_median=.5, percentile=1., floor_factor=.9):
    roi = np.asarray(roi, dtype=bool)
    if image.shape[:2] != roi.shape or not roi.any():
        raise ValueError("Image and RoI shapes differ or the RoI is empty")
    mode = modality(image, roi) if profile == "auto" else profile
    if mode not in ("fundus", "angiography"):
        raise ValueError(f"Unknown imaging modality {mode}")
    gray = image[:, :, 1] if image.ndim == 3 else image
    options = dict(percentile=percentile, floor_factor=floor_factor)
    field = field_mask(roi)
    direct, valid = preprocess(standardize_exposure(gray, roi, exposure_median), field, **options)
    raw, raw_valid = preprocess(gray, roi, **options)
    result = dict(image=image, roi=roi, profile=mode, valid=valid, raw=raw, raw_valid=raw_valid)
    for key, view in views(direct, valid, mode == "fundus"):
        result["view_" + key] = view
    return result


def load_prepared(cache, stem, *, minimal=False):
    with np.load(cache / (stem+".npz"), allow_pickle=False) as a:
        keys = ("view_direct", "roi", "valid", "profile") if minimal else a.files
        data = {key: a[key] for key in keys}
    data["profile"] = str(data["profile"])
    return data


def run(group, cfg):
    out = group.cache
    out.mkdir(parents=True, exist_ok=True)
    group.preview.mkdir(parents=True, exist_ok=True)
    pairs = input_pairs(group.source)
    stems = list(pairs)

    def process(stem):
        data = prepare(*read_input(group.source, stem, pairs), group.profile, **cfg["preprocess"])
        np.savez_compressed(out / (stem+".npz"), **data)
        gray = np.where(data["valid"], data["view_direct"], 0)
        save_png(out / (stem+".png"), np.rint(gray*65535).astype(np.uint16))
        return make_tile(gray, stem)

    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        overview(pool.map(process, stems), group.preview / "step1_1_preprocess.png")
    image_dir = pairs[stems[0]][0].parent.relative_to(group.source).as_posix()
    info = dict(images=stems, image_dir=image_dir, type=group.profile, preprocess=cfg["preprocess"],
                input=cfg["datasets"][group.name]["input"])
    if group.name == "mydata":
        info["input_digest"] = input_digest(pairs)
    write_json(out / "config.json", info)
    print(f"{group.name} | {len(stems)} images -> {out}", flush=True)


if __name__ == "__main__":
    config, groups, _ = cli(__doc__)
    for dataset in groups:
        run(dataset, config)
