"""Single-model postprocessing at a fixed threshold of 0.5 using predictions and optional Step 1 outputs."""
import cv2
import numpy as np


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def morph(m, op, r):
    return cv2.morphologyEx(m.astype("uint8"), op, disk(r)).astype(bool)


def fill(m, max_area):
    n, label, stats, _ = cv2.connectedComponentsWithStats((~m).astype("uint8"), connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] <= max_area
    keep[0] = False
    keep[label[0]] = keep[label[-1]] = keep[label[:, 0]] = keep[label[:, -1]] = False
    return m | keep[label]


def bridge(m, r):
    """Fill only short gaps that a line kernel can span to avoid merging nearby vessels with a disk kernel."""
    pixels = m.astype("uint8")
    result = pixels.copy()
    for theta in np.arange(12) * np.pi / 12:
        x, y = round(r * np.cos(theta)), round(r * np.sin(theta))
        k = np.zeros((2 * r + 1, 2 * r + 1), "uint8")
        cv2.line(k, (r - x, r - y), (r + x, r + y), 1)
        result |= cv2.morphologyEx(pixels, cv2.MORPH_CLOSE, k)
    return result.astype(bool)


def transform(m, op="raw", size=0):
    if op == "close_fill":
        return fill(morph(m, cv2.MORPH_CLOSE, 1), size)
    if op == "raw":
        return m
    if op == "fill":
        return fill(m, size)
    if op == "bridge":
        return bridge(m, size)
    if op == "median":
        return cv2.medianBlur(m.astype("uint8"), 2 * size + 1).astype(bool)
    codes = {
        "close": cv2.MORPH_CLOSE,
        "open": cv2.MORPH_OPEN,
        "dilate": cv2.MORPH_DILATE,
        "erode": cv2.MORPH_ERODE,
    }
    return morph(m, codes[op], size)


def guided(p, guide, radius, eps):
    """Apply a local linear guided filter to smooth low-variance regions while preserving high-variance edges."""
    k = (2 * radius + 1,) * 2

    def mean(x):
        return cv2.blur(x, k)

    u, v = mean(guide), mean(p)
    a = (mean(guide * p) - u * v) / (np.maximum(mean(guide * guide) - u * u, 0) + eps)
    return np.clip(mean(a) * guide + mean(v - a * u), 0, 1)


def initial(
    p,
    hd=None,
    hr=None,
    source="raw",
    weight=0.0,
    sigma=0.0,
    op="raw",
    size=0,
    line=None,
    clean=0,
    smoothing=None,
):
    if smoothing:
        guide = {"hd": hd, "hr": hr, "self": p}[smoothing["guide"]]
        p = guided(p, guide, smoothing["radius"], smoothing["eps"])
    if sigma:
        p = cv2.GaussianBlur(p, (0, 0), sigma)
    m = p >= 0.5
    if source == "raw":
        pass
    elif source == "union":
        m |= hd > 0
    elif source == "intersection":
        m &= hd > 0
    elif source == "gate":
        m &= hr >= 0.5
    elif source in ("hd", "hr", "mask", "vote"):
        if source == "hd":
            extra = hd
        elif source == "hr":
            extra = hr
        elif source == "mask":
            extra = (hd > 0).astype(np.float32)
        else:
            extra = 0.5 * ((hd > 0).astype(np.float32) + (hr >= 0.5))
        m = (1 - weight) * p + weight * extra >= 0.5
    else:
        raise ValueError(source)
    m = transform(m, op, size)
    if clean:
        m = Components(m).select(area=clean)
    return suppress_line(m, **line) if line else m


class Components:
    """Use dilation only to test connectivity so grouping preserves vessel width."""

    def __init__(self, m, gap=0, link=None, shape="ellipse", neighbors=8):
        connected = m if link is None else (m | link)
        if gap:
            kernel = {
                "ellipse": disk(gap),
                "diamond": cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
                "square": np.ones((3, 3), "uint8"),
            }[shape]
            connected = cv2.dilate(
                connected.astype("uint8"), kernel, iterations=1 if shape == "ellipse" else gap
            ).astype(bool)
        n, label = cv2.connectedComponents(connected.astype("uint8"), connectivity=neighbors)
        self.label = label
        self.mask = m
        self.areas = np.bincount(label[m], minlength=n)
        self.areas[0] = 0
        self.order = np.argsort(-self.areas, kind="stable")

    def evidence(self, field, mode):
        # Measure confidence and width only in the original foreground. Exclude the pixels connecting each group.
        idx = self.label[self.mask]
        x = field[self.mask]
        if mode == "peak":
            self.support = np.zeros_like(self.areas, dtype=np.float32)
            np.maximum.at(self.support, idx, x)
        elif mode == "mean":
            self.support = np.bincount(idx, weights=x, minlength=len(self.areas)) / np.maximum(
                self.areas, 1
            )
        else:
            raise ValueError(mode)
        return self

    def select(self, area=0, rel=0.0, top=0, score=0.0, larger=0, rescue=False):
        ok = self.areas >= max(area, rel * self.areas.max(), 1)
        if top:
            ok[self.order[top:]] = False
        if score:
            good = self.support >= score
            ok = (ok | good) if rescue else (ok & good)
            if larger:
                ok |= self.areas >= larger
        return self.mask & ok[self.label]


def components(
    m,
    p,
    hd,
    hr,
    gap=0,
    link="none",
    radius=0,
    measure=None,
    mode="mean",
    shape="ellipse",
    neighbors=8,
):
    # Use weak links only for grouping and exclude them from the final mask.
    if link == "none":
        support = None
    elif link == "hd":
        support = hd > 0
    elif link == "hr":
        support = hr >= 0.5
    elif link == "close":
        support = morph(m, cv2.MORPH_CLOSE, radius)
    elif link == "blur":
        support = cv2.GaussianBlur(p, (0, 0), radius) >= 0.5
    else:
        raise ValueError(link)
    c = Components(m, gap, support, shape, neighbors)
    if measure:
        field = {"p": p, "hd": hd, "hr": hr}.get(measure)
        if measure == "width":
            field = cv2.distanceTransform(m.astype("uint8"), cv2.DIST_L2, 5)
        c.evidence(field, mode)
    return c


def reconstruct(m, p, hd, hr, field="hd", cutoff=0.75, distance=12, quantile=0, steps=0):
    """Keep regions near reliable seeds. The radius is in pixels and steps controls propagation along the mask."""
    if not m.any():
        return m
    evidence = {"hd": hd, "hr": hr, "p": p}[field]
    if quantile:
        cutoff = np.quantile(evidence[m], quantile)
    seeds = (evidence >= cutoff) & m
    if not seeds.any():
        return m
    if steps:
        found = seeds.astype("uint8")
        for i in range(0, distance, steps):
            found = cv2.dilate(found, None, iterations=min(steps, distance - i)) & m
        return found.astype(bool)
    d = cv2.distanceTransform((~seeds).astype("uint8"), cv2.DIST_L2, 5)
    return m & (d <= distance)


def apply(p, hd=None, hr=None, *, pre=None, group=None, select=None, post=None, core=None):
    m = initial(p, hd, hr, **(pre or {}))
    if group or select:
        m = components(m, p, hd, hr, **(group or {})).select(**(select or {}))
    if core:
        m = reconstruct(m, p, hd, hr, **core)
    return transform(m, **(post or {}))


def suppress_line(m, span=0.5, coverage=0.65, band=3.0, margin=5.0, protect=True):
    """Detect unusually long straight lines while preserving crossing branches and junctions."""
    from skimage.morphology import skeletonize

    skeleton = skeletonize(m).astype("uint8")
    dim = min(m.shape)
    hough = cv2.HoughLines(skeleton, 1, np.pi / 720, max(15, round(0.08 * dim)))
    if hough is None:
        return m
    xy = np.argwhere(skeleton)[:, ::-1].astype(np.float32)
    gap = round(0.06 * dim)
    best = 0.0
    segment = None
    for rho, angle in hough[:160, 0]:
        normal = np.array([np.cos(angle), np.sin(angle)])
        tangent = np.array([-normal[1], normal[0]])
        same = xy[np.abs(xy @ normal - rho) <= band]
        if len(same) < span * dim * coverage:
            continue
        pos = np.unique(np.rint(same @ tangent))
        for piece in np.split(pos, np.flatnonzero(np.diff(pos) > gap) + 1):
            length = piece[-1] - piece[0] + 1
            if length < span * dim or len(piece) < coverage * length:
                continue
            strength = len(piece) ** 2 / length
            if strength > best:
                best = strength
                segment = (normal, tangent, rho, piece[0], piece[-1])
    if segment is None:
        return m
    normal, tangent, rho, start, end = segment
    y, x = np.where(m)
    pts = np.stack([x, y], 1).astype(np.float32)
    along = pts @ tangent
    near = (np.abs(pts @ normal - rho) <= margin) & (along >= start) & (along <= end)
    if protect:
        # Preserve the original prediction where continuous foreground crosses the line.
        d = round(margin) + 2
        kernel = np.zeros((2 * d + 1, 2 * d + 1), np.uint8)
        dx, dy = np.rint(d * normal).astype(int)
        cv2.line(kernel, (d - dx, d - dy), (d + dx, d + dy), 1)
        crossings = cv2.morphologyEx(m.astype("uint8"), cv2.MORPH_OPEN, kernel)
        near &= cv2.dilate(crossings, disk(2))[y, x] == 0
    out = m.copy()
    out[y[near], x[near]] = False
    return out
