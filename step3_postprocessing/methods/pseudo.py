"""Fixed-threshold inference with SGA_PL. Use predictions, structure maps, and pseudo-labels from the same image."""
import cv2
import numpy as np
from .postprocess import Components, disk, transform


def dilate(mask, radius):
    if not radius:
        return mask
    return cv2.dilate(mask.astype("uint8"), disk(radius)).astype(bool)


class Fusion:
    def __init__(self, p, s, previous=None, hd=None, hr=None, raw=None):
        if (
            s.shape != p.shape
            or p.ndim != 2
            or not np.isfinite(p).all()
            or p.min() < 0
            or p.max() > 1
        ):
            raise ValueError("SGA_PL must match the 2D floating-point probability map, with probabilities in [0, 1]")
        self.p = p
        self.s = s.astype(bool)
        self.label = self.s.astype(np.float32)
        self.previous = previous
        self.hd, self.hr, self.raw = hd, hr, raw
        self.cache = {}

    def expanded(self, k):
        if k not in self.cache:
            self.cache[k] = dilate(self.s, k)
        return self.cache[k]

    def evidence(self, mode):
        p, m = self.p, self.previous
        if mode in ("p", "standalone"):
            return p
        if mode == "prior":
            return 0.90 * p + 0.05 * (self.hd > 0) + 0.05 * (self.hr >= 0.5)
        if mode == "protect":
            return np.where((p >= 0.5) & ~m & ~self.s, 0, p)
        if mode == "trim":
            return np.where((p >= 0.5) & ~m, 0, p)
        if mode == "mask":
            return 0.75 * p + 0.25 * m
        if mode == "hr":
            return 0.85 * p + 0.15 * self.hr
        if mode == "hd":
            return 0.9 * p + 0.1 * self.hd
        raise ValueError(mode)

    def diffuse(self, kind, r):
        if kind == "plain":
            return self.s
        key = (kind, r)
        if key not in self.cache:
            if kind == "dilate":
                z = self.expanded(r)
            elif kind == "gaussian":
                z = cv2.GaussianBlur(self.s.astype("float32"), (0, 0), r)
            elif kind == "distance":
                d = cv2.distanceTransform((~self.s).astype("uint8"), cv2.DIST_L2, 5)
                z = np.exp(-d / r)
            elif kind in ("geodesic", "network"):
                z = self.s.astype("float32")
                permeability = self.p if kind == "network" else np.maximum(self.p, self.hr)
                for _ in range(r):
                    z = np.maximum(z, cv2.dilate(z, None) * permeability)
            else:
                raise ValueError(kind)
            self.cache[key] = z
        return self.cache[key]

    def weighted(self, model="p", w=0.49, kind="gaussian", r=2.0, alpha=0.5, mix=0.0):
        # Nonnegative weights sum to 1. Combine the original mask and the diffused response to define the boundary.
        if not 0 <= w <= 1 or not 0 <= alpha <= 1 or not 0 <= mix <= 1:
            raise ValueError("Weights must be between 0 and 1")
        key = ("model", model, mix)
        if key not in self.cache:
            a = self.evidence(model).astype(np.float32)
            if mix:
                a = cv2.addWeighted(a, 1 - mix, self.previous.astype(np.float32), mix, 0.0)
            self.cache[key] = a
        a = self.cache[key]
        layer = ("pseudo", kind, r, alpha)
        if layer not in self.cache:
            q = self.diffuse(kind, r).astype(np.float32)
            self.cache[layer] = cv2.addWeighted(self.label, 1 - alpha, q, alpha, 0.0)
        return cv2.addWeighted(a, 1 - w, self.cache[layer], w, 0.0) >= 0.5

    def joint(self, w, r, alpha, beta, mix, model, steps):
        # The Gaussian term smooths contours. Propagation along the model response expands the mask only outward.
        key = ("joint", r, alpha, beta, steps, model == "standalone")
        if key not in self.cache:
            if alpha < 0 or beta < 0 or alpha + beta > 1:
                raise ValueError("The two diffusion weights must sum to at most 1")
            a = self.diffuse("gaussian", r)
            b = self.diffuse("network" if model == "standalone" else "geodesic", steps)
            self.cache[key] = self.label * (1 - alpha - beta) + alpha * a + beta * b
        layer = ("model", model, mix)
        if layer not in self.cache:
            val = self.evidence(model).astype(np.float32)
            if mix:
                val = cv2.addWeighted(val, 1 - mix, self.previous.astype(np.float32), mix, 0)
            self.cache[layer] = val
        return cv2.addWeighted(self.cache[layer], 1 - w, self.cache[key], w, 0.0) >= 0.5

    def predict(
        self,
        method="blend",
        model="p",
        w=0.45,
        r=0,
        kind="plain",
        alpha=1.0,
        mix=0.0,
        beta=0.0,
        steps=16,
    ):
        if method == "joint":
            return self.joint(w, r, alpha, beta, mix, model, steps)
        if method == "weighted":
            return self.weighted(model, w, kind, r, alpha, mix)
        s, m = self.s, self.previous
        if method == "base":
            return self.p >= 0.5
        if method == "previous":
            return m
        if method == "sga":
            return self.expanded(r)
        if method == "gate":
            return m & self.expanded(r)
        if method == "both":
            return (m & self.expanded(r)) | (s & dilate(m, r))
        if method == "union":
            return m | s
        if method == "blend":
            a = self.evidence(model)
            aux = self.diffuse(kind, r)
            if alpha != 1:
                aux = (1 - alpha) * s + alpha * aux
            return (1 - w) * a + w * aux >= 0.5
        raise ValueError(method)


def finish(m, clean=0, op="raw", size=0):
    if clean:
        m = Components(m).select(area=clean)
    return transform(m, op, size)
