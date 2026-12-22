"""Load structural features, RoI masks, and split-specific labels from the Step 1 manifest."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

FEATURE_DIRS = {
    "lambda1": "Lambda1_all",
    "lambda2": "Lambda2_all",
    "qx": "Qx_All",
    "qy": "Qy_All",
}
FEATURE_KEYS = tuple(FEATURE_DIRS)
PRIOR_FILES = {
    "response": "step1_2_output_HighDiceJerman/raw/{stem}.png",
    "heat": "step1_3_output_HighRecallHeatmap/{stem}.png",
}


def scan_cases(side_cfg: dict, selection: str = "all") -> list[str]:
    """Command-line selections must stay within the configured case split."""
    cases = side_cfg["cases"]
    if selection == "all":
        return list(cases)
    ids = [s.strip() for s in selection.split(",") if s.strip()]
    if not ids or len(ids) != len(set(ids)) or set(ids) - cases.keys():
        raise ValueError(f"Case list {selection!r} is empty, contains duplicates, or includes cases outside data.{side_cfg['role']}")
    return ids


def _label_path(side_cfg: dict, dataset: str, cid: str) -> Path:
    root = Path(side_cfg["label_root"]) / dataset
    number = int(cid.split("_")[0])
    if side_cfg["role"] == "train":
        target = side_cfg.get("target", "SGA_PL")
        if target == "step1_2":
            return Path(side_cfg["root"]) / dataset / "step1_2_output_HighDiceJerman" / "binary" / f"{cid}.png"
        if target == "SGA_PL":
            return root / "SGA_PL" / f"{number}_fake_label.png"
        raise ValueError(f"Unknown training target {target!r}")
    if side_cfg["role"] != "test":
        raise ValueError(f"Unknown split {side_cfg['role']}")
    folder = root / "Target_ForEvaluationOnly"
    paths = [folder / f"{number}-target{suffix}.png" for suffix in ("", "-bw")]
    matches = [p for p in paths if p.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one manual annotation for case {cid} in {folder}, found {len(matches)}")
    return matches[0]


def load_label_roi(side_cfg: dict, case_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the label and RoI for the current split for use in the pipeline and standalone evaluation."""
    if case_id not in side_cfg["cases"]:
        raise ValueError(f"Case {case_id} is outside data.{side_cfg['role']}")
    dataset = side_cfg["cases"][case_id]
    root = Path(side_cfg["root"]) / dataset
    cache = root / "step1_1_output_preprocess" / f"{case_id}.npz"
    if not cache.is_file():
        raise FileNotFoundError(f"Missing cache for {dataset}/{case_id}. Run python step1_preprocessing/step1_main.py --dataset {dataset} first.")
    with np.load(cache, allow_pickle=False) as data:
        mask = data["roi"].astype(bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError(f"Expected a nonempty 2D RoI mask for {dataset}/{case_id}")
    path = _label_path(side_cfg, dataset, case_id)
    if not path.is_file() and side_cfg["role"] == "train":
        hint = ("Rerun Step 1.2." if side_cfg.get("target") == "step1_2"
                else "Use --high-dice to train on automatic Step 1.2 masks.")
        raise FileNotFoundError(f"Missing training mask {path}. {hint}")
    with Image.open(path) as img:
        pixels = np.asarray(img.convert("L"))
        label = (pixels > (0 if pixels.max() <= 1 else 127)).astype(np.float32)
    if label.shape != mask.shape:
        raise ValueError(f"Label and RoI dimensions differ for {dataset}/{case_id}")
    return label, mask


def load_features(side_cfg: dict, case_id: str, sigmas: list | None = None, priors: list | None = None) -> dict:
    """Load the four Step 1.5 feature groups. Inference requires no labels or RoI masks.

    priors selects 16-bit Step 1.2 and 1.3 responses from PRIOR_FILES and stores them in features["prior"] scaled to [0, 1]."""
    dataset = side_cfg["cases"][case_id]
    structural = Path(side_cfg["root"]) / dataset / "step1_5_output_StructuralFeature"
    spatial = None
    features = {}
    manifest = structural / "config.json"
    # Existing Step 1 caches without a feature manifest contain nine scales.
    count = json.loads(manifest.read_text(encoding="utf-8"))["max_sigma"] if manifest.is_file() else 9
    channels = np.arange(count) if sigmas is None else np.asarray(sigmas) - 1
    if channels.size == 0 or channels.min() < 0 or channels.max() >= count:
        raise ValueError(f"Step 1 prepared scales 1 through {count}, but Step 2 requested {sigmas}. "
                         "Increase hessian_features.max_sigma and rerun Step 1.5.")
    for key, folder in FEATURE_DIRS.items():
        path = structural / f"{folder}_original_sigma1to{count}" / f"{case_id}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {key} for {dataset}/{case_id}. Rerun Step 1 for {dataset}.")
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        if spatial is None:
            spatial = array.shape[:2]
        if array.ndim != 3 or array.shape != (*spatial, count):
            raise ValueError(f"Expected shape {(*spatial, count)} for {path}, got {array.shape}")
        features[key] = np.ascontiguousarray(array[:, :, channels], dtype=np.float32)
        if not np.isfinite(features[key]).all():
            raise ValueError(f"{path} contains NaN or infinite values")

    if priors:
        if len(set(priors)) != len(priors) or any(name not in PRIOR_FILES for name in priors):
            raise ValueError(f"Unknown or duplicate prior channels {priors}")
        maps = []
        for name in priors:
            path = Path(side_cfg["root"]) / dataset / PRIOR_FILES[name].format(stem=case_id)
            with Image.open(path) as img:
                array = np.asarray(img)
            if array.dtype != np.uint16 or array.shape != spatial:
                raise ValueError(f"Expected a 16-bit response of shape {spatial} at {path}, got {array.dtype} {array.shape}")
            maps.append(array.astype(np.float32) / 65535.)
        features["prior"] = np.stack(maps, axis=-1)

    return features


def scale_lambda(features, gain):
    """Apply the same gain to both eigenvalue channels in memory."""
    if np.isscalar(gain) and gain == 1:
        return features
    return {**features, "lambda1": features["lambda1"] * gain,
            "lambda2": features["lambda2"] * gain}


def prepare_features(features, data):
    """Adjust λ contrast for the current input and optionally append neighborhood features. Keep Q and the disk cache unchanged."""
    gain = data.get("lambda_gain", 1.0)
    prior = features.get("prior")
    # Normalize the upper quartile of positive curvature on vessel candidates.
    if data.get("lambda_norm") == "half":
        amp = np.hypot(features["qx"][..., 0], features["qy"][..., 0])
        candidates = features["lambda2"][amp > .75]
        if len(candidates) >= 128:
            peak = candidates.max(axis=-1)
            sample = peak[peak > 0]
            if sample.size >= 128:
                reference = max(float(np.quantile(sample, .75)), 1e-6)
                gain *= min(2., max(.5, .075 / reference)) ** .5
    scaled = scale_lambda(features, gain)
    radii = data.get("context_radii", [])
    if radii:
        scaled = append_context(scaled, radii)
    if prior is not None:
        # Append scalar priors only to the λ channels because transposes and flips change the signs of Q components.
        scaled = {**scaled, "lambda1": np.concatenate((scaled["lambda1"], prior), axis=-1),
                  "lambda2": np.concatenate((scaled["lambda2"], prior), axis=-1)}
    return scaled


def axis_context(summary, radii):
    """Sample symmetrically along the decoded axis and normal. Use zeros outside the image or where orientation is missing."""
    h, w = summary.shape[:2]
    y, x = np.ogrid[:h, :w]
    qx, qy = summary[..., 2], summary[..., 3]
    angle = .5 * np.arctan2(qy, qx)
    tx, ty = np.cos(angle), np.sin(angle)
    valid = np.hypot(qx, qy) > 1e-5
    out = []
    pad = max(radii)
    padded = np.pad(summary, ((pad, pad), (pad, pad), (0, 0)))
    for radius in radii:
        dx = np.rint(radius * tx).astype(np.int32)
        dy = np.rint(radius * ty).astype(np.int32)
        along = .5 * (padded[pad+y+dy, pad+x+dx] + padded[pad+y-dy, pad+x-dx])
        across = .5 * (padded[pad+y+dx, pad+x-dy, 0] + padded[pad+y-dx, pad+x+dy, 0])
        along[..., 1] = across
        along[~valid] = 0
        out.append(along)
    return out


def append_context(features, radii):
    """Each radius adds a pair of inputs to each branch while retaining the original scales."""

    qx, qy = features["qx"], features["qy"]
    heat = np.hypot(qx[..., 0], qy[..., 0])
    ridge = np.maximum(features["lambda2"].max(axis=-1), 0)
    summary = np.stack([heat, ridge, qx.mean(-1), qy.mean(-1)], axis=-1)
    pooled = axis_context(summary, radii)
    extra = np.stack(pooled, axis=2)
    return {k: np.concatenate((features[k], extra[..., i]), axis=-1)
            for i, k in enumerate(("lambda1", "lambda2", "qx", "qy"))}


def load_image(side_cfg: dict, case_id: str) -> np.ndarray:
    dataset = side_cfg["cases"][case_id]
    folder = Path(side_cfg["root"]) / dataset / "step1_5_output_StructuralFeature"
    with Image.open(folder / "image_original" / f"{case_id}.png") as img:
        return np.asarray(img.convert("L"), dtype=np.float32) / 255.0


def load_case(side_cfg: dict, case_id: str, with_aux: bool = False,
              sigmas: list | None = None, priors: list | None = None) -> dict:
    """Load a case for training or data checks. Full-image inference calls load_features directly."""
    label, mask = load_label_roi(side_cfg, case_id)
    features = load_features(side_cfg, case_id, sigmas, priors=priors)
    if features["lambda1"].shape[:2] != mask.shape:
        raise ValueError(f"Feature and RoI dimensions differ for {case_id}")
    case = {"case_id": case_id, "features": features, "label": label, "mask": mask}
    if with_aux:
        case["image"] = load_image(side_cfg, case_id)
        if case["image"].shape != mask.shape:
            raise ValueError(f"Display image and RoI dimensions differ for {case_id}")
    return case
