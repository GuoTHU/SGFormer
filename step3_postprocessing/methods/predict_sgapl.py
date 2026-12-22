"""Generate a binary mask from model probabilities, the corresponding SGA_PL pseudo-label, and optional structural responses."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "methods"

from .config import DEFAULT_CONFIG, load_config
from .image_io import read_map, save_mask
from .pseudo import Fusion


def segment(p, s, profile="light", *, hd=None, hr=None, raw=None, config=None):
    """The light and gaussian profiles use probabilities and pseudo-labels. The full profile also needs three response maps in [0, 1]."""
    config = config or load_config()
    previous = None
    if profile == "full":
        from .ridges import process

        for x in (hd, hr, raw):
            if (
                x is None
                or x.shape != p.shape
                or not np.isfinite(x).all()
                or x.min() < 0
                or x.max() > 1
            ):
                raise ValueError("The full profile requires High Dice, High Recall, and raw Jerman responses aligned with the probability map")
        previous = process(p, hd, hr, raw, **config.ridges)
    elif profile not in ("light", "gaussian"):
        raise ValueError(profile)
    return Fusion(p, s, previous, hd, hr, raw).predict(**config.sgapl[profile])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--prob", type=Path, required=True, help="Step 2 probability map as a 2D floating-point .npy array")
    ap.add_argument("--sgapl", type=Path, required=True, help="Binary SGA_PL mask for the same image in PNG format")
    ap.add_argument("--profile", choices=["light", "gaussian", "full"], default="light")
    ap.add_argument("--hd", type=Path)
    ap.add_argument("--hr", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() or args.out.suffix.lower() != ".png":
        ap.error("Specify a new PNG file for the output")
    cv2.setNumThreads(1)
    p = np.load(args.prob, allow_pickle=False).astype(np.float32)
    s = read_map(args.sgapl, p.shape, True)
    kw = {}
    if args.profile == "full":
        if not (args.hd and args.hr and args.raw):
            ap.error("The full profile requires --hd, --hr, and --raw")
        kw = {k: read_map(getattr(args, k), p.shape) for k in ["hd", "hr", "raw"]}
    z = segment(p, s, args.profile, config=load_config(args.config), **kw)
    save_mask(args.out, z)
    print(args.out)
