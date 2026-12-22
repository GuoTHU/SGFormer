"""Step 1.3. Propagate grayscale confidence from the Jerman mask without using vessel annotations."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import math
from shutil import copyfile

import cv2
import numpy as np
from scipy.sparse import diags
from scipy.sparse.csgraph import dijkstra

from jerman.config import cli, prepared_stems, read_json, versions, write_json
from step1_1_preprocess import (field_mask, gaussian, load_prepared, make_tile, modality,
                                   overview, preprocess, read_gray, save_png,
                                   standardize_exposure)
from step1_2_high_dice import filter_image, line_support


# Together with the median Jerman intensity, this sets the RoI area reserved for weak branches.
ALLOWANCE = {"angiography": .06, "fundus": .11}
WIDTHS = ((.55, 2), (.75, 3.5), (1., 5), (1.5, 5), (2., 7))
PATH_DECAY = .999


def distance_to_mask(seed):
    return cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2,
                                 cv2.DIST_MASK_PRECISE)


def contrast_units(values, sample):
    """Estimate typical background fluctuations away from detected main vessels."""
    median, upper = np.percentile(values[sample], (50, 85)).astype(np.float32)
    return np.clip((values - median) / max(upper - median, 1e-6), 0, 10)


@lru_cache(maxsize=64)
def stripe_kernel(width, length, direction):
    """Integrate along the tangent and compare the dark center with the two bright parallel bands."""
    angle = direction * (np.pi / 12)
    r = math.ceil(max(3.5 * width, 2.3 * length))
    y, x = np.mgrid[-r:r+1, -r:r+1]
    tangent = (x * np.cos(angle) + y * np.sin(angle)) / length
    normal = (-x * np.sin(angle) + y * np.cos(angle)) / width

    def stripe(offset):
        a = np.exp(-.5 * (tangent**2 + (normal-offset)**2))
        return a.astype(np.float32) / np.float32(a.sum())

    return .5 * (stripe(2.5) + stripe(-2.5)) - stripe(0.)


def stripe_support(x, sample, valid, widths):
    terms = []
    for width, length in widths:
        best = np.zeros_like(x)
        for direction in range(12):
            kernel = stripe_kernel(width, length, direction)
            np.maximum(best, cv2.filter2D(x, -1, kernel), out=best)
        terms.append(contrast_units(best, sample) * valid)
    return gaussian(np.mean(terms, axis=0), .75)


def direction_contrast(e, sample, valid):
    """Favor directional structures and downweight textures that respond in every direction."""
    signal = np.log(e + .05)
    best = np.full_like(e, -np.inf)
    total = np.zeros_like(e)
    for angle in np.arange(16) * np.pi / 16:
        dx, dy = round(7 * np.cos(angle)), round(7 * np.sin(angle))
        k = np.zeros((15, 15), np.uint8)
        cv2.line(k, (7-dx, 7-dy), (7+dx, 7+dy), 255, 1, cv2.LINE_AA)
        response = cv2.filter2D(signal, -1, k.astype(np.float32) / np.float32(k.sum()))
        total += response
        np.maximum(best, response, out=best)
    return gaussian(contrast_units(best-total/16, sample) * valid, .7)


def fundus_evidence(x, valid, sample):
    """Fuse unscreened Jerman responses, narrow line templates, and locally normalized weak vessel responses."""
    narrow = WIDTHS[:3]
    smooth = gaussian(x, 5)
    std = np.sqrt(np.maximum(gaussian(x*x, 5) - smooth*smooth, 0))
    normalized = (x - smooth) / (std + .02)
    direct = stripe_support(x, sample, valid, narrow)
    local = stripe_support(normalized, sample, valid, narrow)
    _, jerman = filter_image(x, valid, noise_reference=True)
    lines = line_support(x, valid, True)
    e = 10 * gaussian(jerman + lines**2, .8) + direct**2 + local**2 + .1
    # Extend the interior into the dark rim to avoid strong responses from the camera border.
    for _ in range(5):
        e = np.where(valid, e, cv2.dilate(e, None) * .6)
    return np.maximum(e, .05)


def local_gain(x, e, valid, sample, fundus):
    def mean(a, region):
        w = region.astype(np.float32)
        return gaussian(a*w, 12) / np.maximum(gaussian(w, 12), .01)

    log_strength = np.log(.1+e)
    local = mean(log_strength, sample)
    gain = np.clip(np.exp(np.median(log_strength[sample]) - local), .1, 8)
    if fundus:
        return gain
    illumination = mean(x, valid)
    return np.sqrt(gain) * np.median(illumination[valid]) / (illumination + .01)


def travel_cost(resistance, seed, roi):
    """Compute the shortest weighted distance from any Jerman pixel on an 8-connected grid."""
    cost = resistance.astype(np.float64)
    cost[~roi] = np.inf
    w = roi.shape[1]
    steps = [1, w, w-1, w+1]
    weights = []
    for step in steps:
        edge = .5 * (cost.ravel()[:-step] + cost.ravel()[step:])
        if step in (w-1, w+1):
            edge *= math.sqrt(2)
        if step != w:
            # Prevent connections between the end of one row and the beginning of the next.
            start = 0 if step == w-1 else w-1
            edge[start::w] = np.inf
        weights.append(edge)
    graph = diags(weights+weights, steps+[-k for k in steps],
                  shape=(roi.size, roi.size), format="csr")
    paths = dijkstra(graph, directed=True, indices=np.flatnonzero(seed), min_only=True)
    return paths.reshape(roi.shape).astype(np.float32)


def connected_support(score, seed, roi, decay=PATH_DECAY):
    """Maximize the weakest evidence along a path from a seed, with slight decay at each step."""
    cap = np.where(roi, score, 0).astype(np.float32)
    cap[seed] = np.max(cap) + 1
    out = cap * seed
    # Monotone updates give every positive pixel a nondecreasing path back to the original mask.
    for i in range(max(score.shape)):
        nxt = np.maximum(out, np.minimum(cap, cv2.dilate(out, None)*decay))
        if i % 16 == 15 and np.array_equal(out, nxt):
            break
        out = nxt
    return out


def vessel_support(x, valid, seed, roi, distance, fundus):
    sample = valid & (distance > 2)
    if not sample.any():
        sample = valid
    if fundus:
        e = fundus_evidence(x, valid, sample)
        adjusted = e * local_gain(x, e, valid, sample, True)
        cost = travel_cost((adjusted + .01)**-2, seed, roi)
        prior = .6 + direction_contrast(e, sample, valid)
        strength = adjusted * prior
    else:
        e = stripe_support(x, sample, valid, WIDTHS)**2 + .1
        cost = travel_cost(e**-2, seed, roi)
        gain = local_gain(x, e, valid, sample, False)
        strength = e * gain / (1 + distance)
    return strength / np.sqrt(cost+.1)


def shade(p, seed, roi, distance):
    """Suppress weak background using local means and distance to the original mask while preserving the 0.5 contour."""
    high = p >= .5
    near = np.exp(-distance/4)
    smooth = gaussian(p, 1.25)
    inner = .5 * (np.clip((p-.5)/.4, 0., 1.) + np.clip(2*smooth-1, 0., 1.))
    outer = np.minimum(p*2, 1.) * np.minimum(2*smooth, 1.)
    inside = .5 + .4 * inner * (.5+.5*near)
    outside = .5 * (.75 * outer**2 + .25 * near)
    tones = np.where(high, inside, np.minimum(outside, 32767/65535))
    tones[seed] = p[seed]
    # Grayscale reconstruction connects bright pixels to the original mask along at least one path without further decay.
    result = connected_support(tones, seed, roi, decay=1.)
    result[seed] = p[seed]
    if not np.array_equal(result >= .5, high):
        raise RuntimeError("Grayscale mapping changed the 0.5 contour")
    return result


def probability_map(support, response, seed, roi, profile, area_scale, allowance=ALLOWANCE):
    """Set the midpoint from the area limit. Return uncalibrated grayscale confidence and metadata."""
    out = np.zeros_like(support, dtype=np.float32)
    out[seed] = .9 + .1 * response[seed]
    median = float(np.median(response[seed]))
    extra = min(.25, allowance[profile] / max(median, .1))
    # Limit growth from sparse seeds so a few structures cannot fill the background.
    budget = int(area_scale * min(extra * roi.sum(), 3 * seed.sum()))
    candidates = roi & ~seed & (support > 0)
    budget = min(budget, int(candidates.sum()))
    cut = None
    if budget:
        values = support[candidates]
        cut = float(np.partition(values, values.size-budget)[values.size-budget])
        # P(cut) = 0.5. All seeds score higher than propagated candidates.
        y = (values.astype(np.float64) / cut)**.75
        p = .9*y/(.8+y)
        # Preserve near-threshold classifications during 16-bit quantization.
        out[candidates] = np.where(values >= cut, np.maximum(p, .5),
                                   np.minimum(p, 32767 / 65535))
    return out, dict(seed_median=median, allowance_pixels=budget, midpoint=cut)


def heatmap(image, roi, response, seed, *, area_scale=1., profile="auto"):
    """Return a grayscale heatmap and metadata from the image, field of view, Jerman response in [0, 1], and binary mask."""
    roi = np.asarray(roi, dtype=bool)
    if profile == "auto":
        profile = modality(image, roi)
    gray = image[:, :, 1] if image.ndim == 3 else image
    x, valid = preprocess(standardize_exposure(gray, roi), field_mask(roi))
    return heatmap_prepared(x, valid, roi, profile, response, seed, area_scale)


def heatmap_prepared(x, valid, roi, profile, response, seed, area_scale=1., allowance=ALLOWANCE):
    """Combine cached grayscale and valid regions from Step 1.1 with Step 1.2 outputs to build a high-recall heatmap."""
    seed = np.asarray(seed, dtype=bool)
    roi = np.asarray(roi, dtype=bool)
    response = np.asarray(response, dtype=np.float32)
    if (roi.ndim != 2 or not roi.any() or min(roi.shape) < 3
            or any(a.shape != roi.shape for a in (x, valid, seed, response))):
        raise ValueError("Image and mask must have the same size, at least 3 by 3, and a nonempty field of view")
    if not np.isfinite(area_scale) or area_scale <= 0:
        raise ValueError("area_scale must be finite and positive")
    if (seed[~roi].any() or not np.isfinite(response).all() or
            response.min() < 0 or response.max() > 1 or np.any((response > 0) != seed)):
        raise ValueError("Jerman responses must lie in [0, 1] and their nonzero pixels must match the binary mask within the field of view")
    if profile not in ALLOWANCE:
        raise ValueError("Unknown image modality")
    info = dict(profile=profile, seed_pixels=int(seed.sum()), roi_pixels=int(roi.sum()))
    if not seed.any():
        return np.zeros(roi.shape, np.float32), dict(**info, seed_median=None, allowance_pixels=0, midpoint=None)

    dist = distance_to_mask(seed)
    if np.ptp(x[valid]) == 0 or np.array_equal(seed, roi):
        # Use only seeds and geometric distance when the original image has no contrast.
        evidence = 1 / (1 + dist)**2
    else:
        evidence = vessel_support(x, valid, seed, roi, dist, profile == "fundus")
    support = connected_support(evidence, seed, roi)
    result, report = probability_map(support, response, seed, roi, profile, area_scale, allowance)
    return shade(result, seed, roi, dist), dict(**info, **report)


MIDPOINT = 32768


def gray16(p):
    return np.rint(np.clip(p, 0, 1).astype(np.float64)*65535).astype(np.uint16)


def gray8(p16):
    # Avoid uint16 overflow. Map 32767 to 127 and 32768 to 128.
    return ((p16.astype(np.uint32)+128)//257).astype(np.uint8)


def run(group, cfg):
    source, out = group.jerman, group.heatmap
    stems = prepared_stems(group, cfg)
    options = cfg["high_recall"]
    area_scale = options["area_scale"]
    budget = options["allowance"]
    allowance = {"angiography": budget["coronary"], "fundus": budget["fundus"]}
    path = source / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run python step1_main.py --step 2 for {group.name} first")
    old = read_json(path)
    if (old["images"] != stems or old.get("high_dice") != cfg["high_dice"]
            or old.get("preprocess") != cfg["preprocess"]):
        raise ValueError(f"Settings for {group.name} changed. Rerun Step 1.2")
    for folder in ("gray8", "binary_05", "preview"):
        (out / folder).mkdir(exist_ok=True, parents=True)

    def one(stem):
        name = stem + ".png"
        j = read_gray(source / name)
        mask = read_gray(source / "binary" / name)
        if j.dtype != np.uint16 or not np.isin(mask, [0, 255]).all():
            raise ValueError(f"{stem} requires a 16-bit Jerman response and a 0/255 mask")
        seed = mask > 0
        response = j.astype(np.float32)/65535
        item = load_prepared(group.cache, stem, minimal=True)
        roi = item["roi"]
        if item["profile"] != old["profiles"][stem]:
            raise ValueError(f"The modality of {stem} changed. Rerun Step 1.2")
        p, record = heatmap_prepared(item["view_direct"], item["valid"], roi, item["profile"],
                                     response, seed, area_scale, allowance)
        if not np.isfinite(p).all() or p[~roi].any() or not (0 <= p.min() <= p.max() <= 1):
            raise ValueError(f"Invalid heatmap values for {stem}")
        arr = gray16(p)
        small = gray8(arr)
        high = arr >= MIDPOINT
        if (not high[seed].all() or not np.array_equal(high, small >= 128)
                or not np.array_equal(high, p >= .5)):
            raise ValueError(f"Quantization or seed coverage check failed for {stem}")
        save_png(out / name, arr)
        save_png(out / "gray8" / name, small)
        save_png(out / "binary_05" / name, high.astype(np.uint8)*255)
        return dict(**record, positive_pixels=int(high.sum())), make_tile(small, stem)

    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        results = list(pool.map(one, stems))
    overview([t for _, t in results], out / "preview" / "overview.png")
    record = dict(version=1, source=source.name, dataset=group.source.name,
               png_max=65535, midpoint_u16=MIDPOINT, midpoint_u8=128,
               area_scale=area_scale, allowance=allowance, decay=PATH_DECAY,
               **versions(),
               images={name: row[0] for name, row in zip(stems, results)})
    write_json(out / "config.json", record)
    group.preview.mkdir(exist_ok=True, parents=True)
    copyfile(out / "preview/overview.png", group.preview / "step1_3_high_recall.png")
    print(f"{group.name} | {len(stems)} images -> {out}", flush=True)


if __name__ == "__main__":
    from step1_4_visualize import gallery

    config, groups, _ = cli(__doc__)
    for dataset in groups:
        run(dataset, config)
    gallery(groups)
