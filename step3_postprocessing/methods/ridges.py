"""Use the unclipped Jerman response to detect long straight structures crossing the mask boundary."""
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize

from .postprocess import Components, disk, initial, transform


def ridge_points(raw):
    """Apply non-maximum suppression along the local Hessian normal."""
    s = cv2.GaussianBlur(raw, (0, 0), 1.5)
    d = cv2.Sobel(s, -1, 1, 1)
    xx = cv2.Sobel(s, -1, 2, 0)
    yy = cv2.Sobel(s, -1, 0, 2)
    t = cv2.phase(yy - xx, -2 * d) * 0.5
    tx, ty = np.cos(t), np.sin(t)
    y, x = np.indices(s.shape, dtype="float32")
    u = cv2.remap(s, x - tx, y - ty, cv2.INTER_LINEAR)
    v = cv2.remap(s, x + tx, y + ty, cv2.INTER_LINEAR)
    near = (s >= u) & (s > v) & (s > 0.08)
    return near, t


@dataclass
class Segment:
    length: int
    cover: float
    inside: int
    outside: int
    confidence: float
    extension: float
    points: np.ndarray


def segments(m, raw, hd, band=3.0, angle=0.3):
    """Detect segments in the full response, foreground response, and prediction skeleton. Measure coverage inside and outside the mask."""
    b, t = ridge_points(raw)
    co = np.argwhere(b)[:, ::-1].astype("float32")
    inside = m[b]
    tx, ty = np.cos(t[b]), np.sin(t[b])
    conf = hd[b]
    strength = raw[b]

    def hough(bb, n):
        lines = cv2.HoughLines(bb.astype("uint8"), 1, np.pi / 360, n)
        return [] if lines is None else lines[:600, 0]

    proposals = []
    used = set()
    for lines in [hough(b, 45), hough(b & m, 23), hough(skeletonize(m), 27)]:
        for rho, theta in lines:
            key = round(rho / 2), round(theta * 100)
            if key in used:
                continue
            used.add(key)
            nx, ny = np.cos(theta), np.sin(theta)
            sel = np.flatnonzero(abs(co @ np.array([nx, ny]) - rho) < band)
            sel = sel[abs(nx * tx[sel] + ny * ty[sel]) > np.cos(angle)]
            if len(sel) < 100 or inside[sel].sum() < 25:
                continue
            projection = co[sel] @ np.array([-ny, nx])
            pos = np.unique(np.rint(projection))
            for piece in np.split(pos, np.flatnonzero(np.diff(pos) > 40) + 1):
                if len(piece) < 90:
                    continue
                lo, hi = piece[0], piece[-1]
                jj = sel[(projection >= lo - 0.5) & (projection <= hi + 0.5)]
                fg = jj[inside[jj]]
                bg = jj[~inside[jj]]
                if len(fg) < 20 or len(bg) < 20:
                    continue
                proposals.append(
                    Segment(
                        len(piece),
                        len(piece) / (hi - lo + 1),
                        len(fg),
                        len(bg),
                        conf[fg].mean(),
                        strength[bg].mean(),
                        co[fg].astype(np.int32),
                    )
                )
    return proposals


def matched(
    proposals, length=150, cover=0.45, confidence=0.7, extension=0.4, outside=50, inside=40
):
    return tuple(
        i
        for i, a in enumerate(proposals)
        if a.length >= length
        and a.cover >= cover
        and a.confidence <= confidence
        and a.extension >= extension
        and a.outside >= outside
        and a.inside >= inside
    )


def erase(mask, hd, proposals, ids, radius=4, protect=1.1):
    if not ids:
        return mask
    mark = np.zeros_like(mask, dtype=np.uint8)
    for i in ids:
        x, y = proposals[i].points.T
        mark[y, x] = 1
    cut = cv2.dilate(mark, disk(radius)).astype(bool)
    if protect <= 1:
        cut &= cv2.dilate(hd, disk(2)) < protect
    return mask & ~cut


def cleanup(m, p, hd, gap=2, area=1000, op="fill", size=20, rescue=None, cutoff=0.0, min_area=0):
    group = Components(m, gap)
    keep = group.select(area=area)
    if rescue:
        # Recover pixels from retained foreground groups without restoring removed line pixels.
        field = p if rescue == "p" else hd
        group.evidence(field, "peak")
        keep |= group.select(area=min_area, score=cutoff)
    return transform(keep, op, size)


def find(m, hd, raw, settings, cache):
    """Merge candidates from complementary angular tolerances before removing artifacts in one pass."""
    accepted = []
    for entry in settings:
        params = entry.get("detect", {})
        key = tuple(sorted(params.items()))
        if key not in cache:
            cache[key] = segments(m, raw, hd, **params)
        options = cache[key]
        accepted.extend(options[i] for i in matched(options, **entry["rule"]))
    return accepted


def process(
    p, hd, hr, raw, *, pre, detect=None, rule=None, remove=None, finish=None, detectors=None
):
    m = initial(p, hd, hr, **pre)
    if rule is not None or detectors:
        ds = detectors or [dict(detect=detect or {}, rule=rule)]
        accepted = find(m, hd, raw, ds, {})
        m = erase(m, hd, accepted, range(len(accepted)), **(remove or {}))
    return cleanup(m, p, hd, **(finish or {}))
