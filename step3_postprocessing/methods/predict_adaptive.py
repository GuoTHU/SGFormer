"""Fuse model probabilities and SGA_PL pseudo-labels by region and threshold at 0.5."""
import argparse
from dataclasses import replace
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "methods"

from .config import DEFAULT_CONFIG, load_config
from .image_io import read_map, save_mask
from .postprocess import Components, fill
from .ridges import process


def blur(x, scale):
    return cv2.GaussianBlur(x, (0, 0), scale)


def contrast(x, short, long, epsilon):
    near = blur(x, short)
    return near / (near + blur(x, long) + epsilon)


def mix(x, y, w):
    return (1 - w) * x + w * y


class Signals:
    """Derive regions only from the pseudo-label S and the filtered structural mask M for the same image."""

    def __init__(self, p, s, hr, raw, m):
        self.s = s
        self.out = m & ~s
        # Estimate background from the mean of low High Recall responses without using the evaluation RoI.
        background = (hr < 0.5).astype(np.float32)
        mean = (raw * background).sum() / max(background.sum(), 1)
        x = blur(raw, 0.5)
        self.strength = x / (x + mean + 0.2 + 1e-6)
        self.inner_ratio = contrast(p, 0.8, 1.5, 0.03)
        self.band = contrast(raw, 1.2, 3.0, 1e-7)
        self.outer_ratio = contrast(p, 1.5, 3.0, 0.03)
        self.distance = cv2.distanceTransform((~s).astype("uint8"), cv2.DIST_L2, 5)

    def scores(self, settings=None):
        opt = settings or load_config().adaptive
        label = self.s.astype(np.float32)
        prior = mix(label, blur(label, opt.inner_scale), 0.7)
        inner = mix(self.strength, self.inner_ratio, opt.inner_ratio)
        outer = mix(self.band, self.outer_ratio, opt.outer_ratio)
        decay = opt.strength * np.exp(-self.distance / opt.decay)
        scores = np.zeros_like(self.strength)
        scores[self.s] = mix(inner, prior, opt.inner_weight)[self.s]
        scores[self.out] = mix(outer, decay, opt.outer_weight)[self.out]
        return scores


def clean(mask, settings=None):
    settings = settings or load_config().adaptive
    if settings.holes:
        mask = fill(mask, settings.holes)
    return Components(mask, settings.gap).select(area=settings.area)


def protect_core(score, p, s, settings=None):
    """Retain the fused response inside dense pseudo-label regions and leave scores elsewhere unchanged."""
    opt = settings or load_config().core
    label = s.astype(np.float32)
    core = s & (blur(label, opt.density_scale) >= opt.min_density)
    # Diffusion has value 1 throughout the pseudo-label interior.
    direct, smooth, diffusion = opt.prior_weights
    prior = direct * label + smooth * blur(label, opt.prior_scale) + diffusion
    previous = cv2.addWeighted(p, 1 - opt.prior_weight, prior, opt.prior_weight, 0.0)
    return np.where(core, np.maximum(score, previous), score)


def infer(p, s, hd, hr, raw, settings=None, *, details=False, protect=False, config=None):
    """p, hd, hr, and raw are float maps in [0, 1]. The binary pseudo-label s must have the same shape."""
    if (
        p.ndim != 2
        or p.size == 0
        or s.shape != p.shape
        or not (np.isin(s, [0, 1]).all() or np.isin(s, [0, 255]).all())
    ):
        raise ValueError("Expected a 2D probability map and a matching binary SGA_PL mask")
    for field in [p, hd, hr, raw]:
        if (
            field.shape != p.shape
            or not np.issubdtype(field.dtype, np.floating)
            or not np.isfinite(field).all()
            or field.min() < 0
            or field.max() > 1
        ):
            raise ValueError("Probability, High Dice, High Recall, and raw Jerman maps must have the same shape and float values in [0, 1]")
    p, hd, hr, raw = [np.ascontiguousarray(z, dtype=np.float32) for z in (p, hd, hr, raw)]
    config = config or load_config()
    settings = settings or config.adaptive
    m = process(p, hd, hr, raw, **config.ridges)
    fields = Signals(p, s.astype(bool), hr, raw, m)
    score = fields.scores(settings)
    if protect:
        score = protect_core(score, p, fields.s, config.core)
    mask = clean(score >= 0.5, settings)
    return (mask, score, m, fields) if details else mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    for key in ["prob", "sgapl", "hd", "hr", "raw", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--holes", type=int, help="Override the maximum hole area to fill in pixels"
    )
    parser.add_argument("--protect-core", action="store_true", help="Protect dense regions inside the pseudo-label (off by default)")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".png" or args.out.exists():
        parser.error("Specify a new .png file for the output")
    cv2.setNumThreads(1)
    p = np.load(args.prob, allow_pickle=False)
    s = read_map(args.sgapl, p.shape, True)
    maps = [read_map(path, p.shape) for path in [args.hd, args.hr, args.raw]]
    config = load_config(args.config)
    if args.holes is not None:
        if args.holes < 0:
            parser.error("--holes must be nonnegative")
        config = replace(config, adaptive=replace(config.adaptive, holes=args.holes))
    mask = infer(p, s, *maps, config=config, protect=args.protect_core)
    save_mask(args.out, mask)


if __name__ == "__main__":
    main()
