"""Step 1.2. Compute High Dice Jerman responses and masks from cached floating-point images."""
from concurrent.futures import ThreadPoolExecutor
import math
from shutil import copyfile

import cv2
import numpy as np

from jerman.config import cli, prepared_stems, versions, write_json
from step1_1_preprocess import (disk, gaussian, load_prepared, overview, prepare,
                                   save_png)

SIGMAS = (1, 1.5, 2, 3, 4, 5)
TAU = 0.75  # Matches the direction field parameter in Step 2


def hessian(image, sigma, valid):
    """Assume unit pixel spacing. Smooth, take two finite differences, and normalize by σ²."""
    dy, dx = np.gradient(gaussian(image, sigma))
    yy, xy = np.gradient(dy)
    xx = np.gradient(dx, axis=1)
    trace = xx + yy
    diff = xx - yy
    cross = 2 * xy
    delta = np.sqrt(diff**2 + cross**2)
    # For dark vessels on bright backgrounds, keep pixels whose largest-magnitude eigenvalue is positive.
    lam = (0.5 * sigma**2) * (trace + delta)
    lam[(trace <= 0) | (lam < 1e-4) | ~valid] = 0
    return lam, diff, cross, delta


def jerman(lam, tau):
    """Piecewise 2D Jerman response. See github.com/timjerman/JermanEnhancementFilter."""
    peak = lam.max()
    if peak <= 0:
        return np.zeros_like(lam)
    x = np.minimum(lam / (tau * peak), 0.5)
    return np.minimum(27 * x**2 * (1 - x) / (1 + x)**3, 1)


def scale_support(image, valid, sigma, lam, diff, cross, delta, xx, yy):
    """Check both sides along the maximum curvature axis to suppress step edges and nonlinear textures."""
    angle = cv2.phase(diff, cross) * 0.5
    d = 2.15 * sigma + 0.8
    dx, dy = d * np.cos(angle), d * np.sin(angle)
    smooth = gaussian(image, np.clip(0.35 * sigma, 0.7, 1.4))
    a = cv2.remap(smooth, xx + dx, yy + dy, cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE) - smooth
    b = cv2.remap(smooth, xx - dx, yy - dy, cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE) - smooth
    contrast = 0.5 * (a + b) - 0.39 * np.abs(a - b)
    line = np.clip(sigma**2 * delta / (lam + 1e-6), 0, 1)
    noise, signal = np.percentile(lam[valid], (75, 99.8))
    ref = max(1.45 * noise + 0.09 * signal, 1e-5)
    z = np.minimum(lam, np.maximum(contrast, 0) * 0.55) / np.float32(ref)
    weight = (0.65 + 0.35 * line) * (z**2 / (z**2 + 1.15))
    return weight, dx / d, dy / d, signal, noise


def refine(image, weighted, valid):
    """Use local background and vessel center intensities to reduce coarse-scale spillover around thin vessels."""
    smooth = gaussian(image, 0.85)
    inside = cv2.erode(smooth, disk(5))
    w = np.maximum(1 - 3 * weighted, 0)**2 * valid
    outside = gaussian(image * w, 4) / np.maximum(gaussian(w, 4), 1e-6)
    contrast = np.maximum(outside - inside, 0)
    pos = (outside - smooth) / (contrast + 1e-6)
    correction = np.clip(2.5 * pos - 0.85, 0.12, 1.15)
    mix = np.clip(contrast / 0.16, 0, 1)
    return np.minimum(weighted * (1 + mix * (correction - 1)), 1)


def filter_image(image, valid, sigmas=SIGMAS, tau=TAU, *, noise_reference=False):
    """Return unweighted and geometry-weighted Jerman responses at the same scales and τ."""
    yy, xx = np.indices(image.shape, dtype=np.float32)
    raw = np.zeros_like(image)
    weighted = np.zeros_like(image)
    # Use bounded gain to compensate for low absolute contrast in dark X-ray regions.
    bg = gaussian(image, 18)
    gain = np.clip((np.median(bg[valid]) + 0.38) / (bg + 0.38), 0.67, 1.5)
    for sigma in sigmas:
        lam, diff, cross, delta = hessian(image, sigma, valid)
        response = jerman(lam, tau)
        np.maximum(raw, response, out=raw)
        support, nx, ny, signal, noise = scale_support(
            image, valid, sigma, lam, diff, cross, delta, xx, yy)
        # Limit peak curvature only in the weighted branch. For fundus images, use a lower curvature percentile
        # so that strong optic disc edges do not suppress fine branches across the image.
        if noise_reference and noise > 0:
            cap = 8 * noise * math.sqrt(sigma)
            local = jerman(np.minimum(lam * gain, np.float32(cap)), tau)
            score = local * support * gain**0.6 * np.float32(math.sqrt(2 / max(1.5, sigma)))
        else:
            cap = signal * 1.35 if signal > 0 else lam.max()
            robust = jerman(np.minimum(lam * gain, np.float32(cap)), tau)
            score = (robust**3 * response)**0.25 * support * gain**0.6
        # Check support along the tangent
        d = max(2.5, 1.1 * sigma)
        tangent = (cv2.remap(score, xx - ny*d, yy + nx*d, cv2.INTER_LINEAR) +
                   cv2.remap(score, xx + ny*d, yy - nx*d, cv2.INTER_LINEAR)) / 2
        score = 0.45 * score + 0.55 * np.minimum(tangent, 1.5 * score)
        np.maximum(weighted, np.minimum(score, 1), out=weighted)
    raw[raw < 0.01] = 0
    return raw, refine(image, weighted, valid)


def postprocess(weighted, valid):
    """Select main coronary vessels and recover weak responses."""
    s = gaussian(weighted, 0.7)
    s[~valid] = 0
    weak = (s > 0.22).astype(np.uint8)
    close = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, disk(5))
    close &= (s > 0.055)
    count, ids, stats, _ = cv2.connectedComponentsWithStats(close, connectivity=8)
    strong = np.bincount(ids[s > 0.56], minlength=count)
    area = stats[:, cv2.CC_STAT_AREA]
    keep = (strong >= 18) & (area >= 130)
    keep[0] = False
    if np.any(keep):
        main = np.argmax(area * keep)
        distance = cv2.distanceTransform((ids != main).astype(np.uint8), cv2.DIST_L2, 5)
        near = np.bincount(ids[distance <= 9], minlength=count) > 0
        keep &= near | ((strong >= strong[main] * 0.6) & (area > 1250))
    # Restore vessel walls by growing retained components by one layer of responsive pixels.
    core = keep[ids]
    edge = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = core | ((edge > 0) & (s > 0.14))
    # Preserve differences in response strength and bring short gaps filled by closing up to the threshold.
    result = np.where(mask, np.maximum(s, 0.14), 0)
    return result, mask


def line_support(image, valid, fundus):
    """Check dark vessels against the mean intensity on both sides. This weight only modulates existing responses."""
    shapes = [(4, 2), (7, 4)]
    if not fundus:
        shapes += [(10, 7), (12, 11)]
    pad = 24
    extended = np.pad(gaussian(image, .85), pad, mode="edge")
    h, w = image.shape
    center = (slice(pad, pad+h), slice(pad, pad+w))
    best = np.zeros_like(image)
    relative = np.zeros_like(image)
    for length, shift in shapes:
        evidence = np.zeros_like(image)
        for angle in np.arange(16) * np.pi / 16:
            # Sample the segment and both parallel reference lines without wrapping at the image boundary.
            c, s = math.cos(angle), math.sin(angle)
            x, y = round(length*c), round(length*s)
            ker = np.zeros((2*length+1, 2*length+1), np.uint8)
            cv2.line(ker, (length-x, length-y), (length+x, length+y), 255, 1, cv2.LINE_AA)
            z = cv2.filter2D(extended, -1, ker.astype(np.float32) / np.float32(ker.sum()))
            dx, dy = round(-shift*s), round(shift*c)
            a = z[pad+dy:pad+dy+h, pad+dx:pad+dx+w] - z[center]
            b = z[pad-dy:pad-dy+h, pad-dx:pad-dx+w] - z[center]
            np.maximum(evidence, (a+b)*.5 - .35*np.abs(a-b), out=evidence)
        mid, upper, peak = np.percentile(evidence[valid], (50, 75, 99.8)).astype(np.float32)
        contrast = (evidence - mid) / max(upper - mid, 1e-4) / 6
        np.maximum(best, np.clip(contrast, 0, 1), out=best)
        np.maximum(relative, np.clip(evidence / max(peak, 1e-4), 0, 1), out=relative)
    return best if fundus else np.sqrt(best * relative)


def refine_wall(image, valid, score, mask):
    """Use lumen and background intensities to adjust one pixel on each side of the mask boundary."""
    def local_mean(weights):
        return gaussian(weights * image, 4) / np.maximum(gaussian(weights, 4), 1e-6)

    inside = local_mean(mask * score)
    outside = local_mean((~mask & valid) * (1-score)**2)
    contrast = np.maximum(outside - inside, 0)
    pos = (outside - gaussian(image, .77)) / np.maximum(contrast, .02)
    gray = .5 + np.minimum(contrast / .08, 1) * np.clip(pos-.5, -.5, .5)
    prior = gaussian(mask.astype(np.float32), 1.)
    kernel = disk(3)
    core = cv2.erode(mask.astype(np.uint8), kernel) > 0
    border = cv2.dilate(mask.astype(np.uint8), kernel) > 0
    return (core | (border & (.6*prior + .4*gray >= .44))) & valid


def recover_branches(mask, fused, direct):
    """Restore long sections lost to directional weighting only where both fused and direct responses agree."""
    lost = (fused & ~mask).astype(np.uint8)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(lost, connectivity=8)
    size = stats[:, cv2.CC_STAT_AREA]
    overlap = np.bincount(ids[direct], minlength=n)
    # Use the main vessel area cutoff and require direct support across at least half of the region.
    keep = (size >= 130) & (2 * overlap >= size)
    keep[0] = False
    return mask | keep[ids]


def bridge_gaps(mask, score):
    """Bridge only short, weakly supported gaps between distinct components with aligned endpoints."""
    alignment = np.zeros_like(score)
    for angle in np.arange(12) * np.pi / 12:
        x, y = round(6*math.cos(angle)), round(6*math.sin(angle))
        line = np.zeros((13, 13), np.uint8)
        cv2.line(line, (6, 6), (6+x, 6+y), 255, 1, cv2.LINE_AA)
        line[6, 6] = 0
        kernel = line.astype(np.float32) / np.float32(line.sum())
        a = cv2.filter2D(score, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        b = cv2.filter2D(score, -1, kernel[::-1, ::-1], borderType=cv2.BORDER_CONSTANT)
        np.maximum(alignment, np.minimum(a, b), out=alignment)

    possible = (score > .09) & (alignment > .22) & ~mask
    n, gaps, stats, _ = cv2.connectedComponentsWithStats(possible.astype(np.uint8))
    if n == 1:
        return mask
    # Compare minimum and maximum foreground labels in the 8-neighborhood. Different labels can join branches.
    count, ids = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    hi = cv2.dilate(ids.astype(np.float32), None)
    lo = cv2.erode(np.where(mask, ids, count).astype(np.float32), None)
    smallest = np.full(n, count, np.float32)
    largest = np.zeros(n, np.float32)
    np.minimum.at(smallest, gaps[possible], lo[possible])
    np.maximum.at(largest, gaps[possible], hi[possible])
    add = (smallest < largest) & (stats[:, cv2.CC_STAT_AREA] < 100)
    return mask | add[gaps]


def segment(valid, weighted, fundus):
    if not fundus:
        return postprocess(weighted, valid)[1]
    # Fine fundus vessels span the entire field, including areas far from the largest connected component.
    weak = ((gaussian(weighted, .65) > .22) & valid).astype(np.uint8)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 50
    keep[0] = False
    return keep[ids]


def combine(p, valid, sigmas, tau, fundus, branches):
    """Filter each view with Jerman, then fuse and repair the results according to the imaging modality."""
    scores = [filter_image(view, valid, sigmas, tau, noise_reference=fundus)[1]
              for view in branches]
    fused = np.mean(scores, axis=0) if fundus else np.median(scores, axis=0)
    supported = fused * (.5 + line_support(p, valid, fundus))
    mask = segment(valid, supported, fundus)
    if fundus:
        score = gaussian(supported, .65) * valid
        mask = bridge_gaps(mask, score)
    else:
        merged_mask = segment(valid, fused, fundus)
        direct_mask = postprocess(scores[0], valid)[1]
        restored = recover_branches(mask, merged_mask, direct_mask)
        score = gaussian(supported, .7) * valid
        mask = refine_wall(p, valid, score, restored)
    result = np.where(mask, np.clip(score, .14, 1.), 0)
    return result, mask


def enhance(image, roi, sigmas=SIGMAS, tau=TAU, *, profile="auto"):
    return enhance_prepared(prepare(image, roi, profile), sigmas, tau)


def enhance_prepared(data, sigmas=SIGMAS, tau=TAU):
    fundus = data["profile"] == "fundus"
    raw, _ = filter_image(data["raw"], data["raw_valid"], sigmas, tau)
    branches = [value for key, value in data.items() if key.startswith("view_")]
    result, mask = combine(data["view_direct"], data["valid"], sigmas, tau, fundus, branches)
    return raw, result, mask


def save_response(path, values, roi, stem):
    if (not np.isfinite(values).all() or np.any(values[~roi])
            or not 0 <= values.min() <= values.max() <= 1):
        raise ValueError(f"Invalid response values or nonzero response outside the RoI for {stem}")
    save_png(path, np.rint(values*65535).astype(np.uint16))


def preview(image, mask, stem):
    scale = 255. / np.iinfo(image.dtype).max
    frame = cv2.convertScaleAbs(image, alpha=scale)
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    frame = frame[:, :, :3].copy()
    color = frame.copy()
    color[mask] = (100, 255, 40)
    tile = cv2.addWeighted(frame, .45, color, .55, 0)
    cv2.rectangle(tile, (0, 0), (96, 32), (25, 25, 25), -1)
    cv2.putText(tile, stem, (7, 23), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.resize(tile, (360, 360), interpolation=cv2.INTER_AREA)


def run(group, cfg):
    out = group.jerman
    stems = prepared_stems(group, cfg)
    options = cfg["high_dice"]
    sigmas, tau = options["sigmas"], options["tau"]
    for part in ("raw", "binary", "preview"):
        (out / part).mkdir(exist_ok=True, parents=True)

    def process(stem):
        data = load_prepared(group.cache, stem)
        image, roi, profile = data["image"], data["roi"], data["profile"]
        raw, result, mask = enhance_prepared(data, sigmas, tau)
        name = f"{stem}.png"
        save_response(out / name, result, roi, stem)
        save_response(out / "raw" / name, raw, roi, stem)
        save_png(out / "binary" / name, mask.astype(np.uint8)*255)
        return profile, preview(image, mask, stem)

    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        results = list(pool.map(process, stems))
    overview([r[1] for r in results], out / "preview" / "overview.png")
    config = dict(version=2, sigmas=sigmas, tau=tau, polarity="dark", spacing=[1, 1],
                  exposure=f"median_to_{cfg['preprocess']['exposure_median']}",
                  preprocess=cfg["preprocess"], high_dice=options, png_max=65535, binary_threshold_uint16=round(.14*65535),
                  **versions(), images=stems,
                  profiles=dict(zip(stems, [r[0] for r in results])))
    group.preview.mkdir(exist_ok=True, parents=True)
    copyfile(out / "preview/overview.png", group.preview / "step1_2_high_dice.png")
    write_json(out / "config.json", config)
    print(f"{group.name} | {len(stems)} images -> {out}", flush=True)


if __name__ == "__main__":
    config, groups, _ = cli(__doc__)
    for dataset in groups:
        run(dataset, config)
