"""Discover input images and match their RoIs consistently across pipeline stages."""

import hashlib
import json
from pathlib import Path


def png_files(folder: Path) -> dict[str, Path]:
    files = {}
    names = set()
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() == ".png":
            key = path.stem.casefold()
            if key in names or key in (".", ".."):
                raise ValueError(f"Ambiguous image name {path.name} in {folder}. Use unique filenames.")
            names.add(key)
            files[path.stem] = path
    return files


def input_pairs(dataset: Path):
    """Return image and optional mask paths keyed by the original filename stem."""
    images = dataset / "Image_raw"
    masks = dataset / "RoI"
    if dataset.name == "ARCADE" and not (images.is_dir() and masks.is_dir()):
        raise ValueError(f"{dataset} requires Image_raw and RoI directories")
    if not images.is_dir():
        images = dataset
    elif png_files(dataset):
        raise ValueError(f"Found images in both {dataset} and Image_raw. Keep them in one directory")
    inputs = png_files(images)
    if not inputs:
        raise ValueError(f"No PNG images in {images}. Add PNG files and run Step 1.")
    roi = png_files(masks) if masks.is_dir() else None
    pairs = {}
    for stem, image in inputs.items():
        mask = None
        if roi is not None:
            matches = [roi[key] for key in (stem, stem + "-mask") if key in roi]
            if not matches:
                raise FileNotFoundError(f"Expected {stem}.png or {stem}-mask.png in {masks}")
            if len(matches) > 1:
                raise ValueError(f"Multiple RoI masks for {stem} in {masks}")
            mask = matches[0]
        pairs[stem] = image, mask
    return pairs


def input_digest(pairs):
    """Detect changed image or mask contents even when the names do not change."""
    digest = hashlib.sha256()
    for stem, paths in sorted(pairs.items()):
        digest.update(stem.encode("utf-8") + b"\0")
        for path in paths:
            digest.update(hashlib.sha256(path.read_bytes()).digest() if path else b"-")
    return digest.hexdigest()


def check_custom_inputs(source: Path, output: Path):
    """Prevent separate stage invocations from combining different custom datasets."""
    manifest = output / "step1_1_output_preprocess" / "config.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            "Add PNGs to datasets/mydata/ and run python run_pipeline.py --dataset mydata --step 1"
        )
    record = json.loads(manifest.read_text(encoding="utf-8"))
    digest = input_digest(input_pairs(source))
    if digest != record.get("input_digest"):
        raise ValueError("Custom images or RoI masks have changed. Rerun Step 1 for mydata.")
    features = output / "step1_5_output_StructuralFeature" / "config.json"
    if not features.is_file() or json.loads(features.read_text(encoding="utf-8"))["input_digest"] != digest:
        raise ValueError("Custom features are missing or outdated. Rerun Step 1 for mydata.")
    return record["images"], digest
