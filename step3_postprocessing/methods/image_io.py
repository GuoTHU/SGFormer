"""Read response maps and write binary masks, including paths with non-ASCII characters."""

import cv2
import numpy as np


def read_map(path, shape, binary=False):
    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) if encoded.size else None
    if image is None or image.shape != shape:
        raise ValueError(f"Cannot read {path} or its dimensions do not match")
    if binary:
        if not (np.isin(image, [0, 1]).all() or np.isin(image, [0, 255]).all()):
            raise ValueError(f"Expected a binary mask at {path}")
        return image > 0
    if image.dtype != np.uint16:
        raise ValueError(f"Expected a 16-bit single-channel structural response at {path}")
    return image.astype(np.float32) / 65535


def save_mask(path, mask):
    ok, encoded = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if not ok:
        raise OSError(f"Failed to encode mask for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())
