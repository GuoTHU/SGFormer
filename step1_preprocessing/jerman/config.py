"""Shared configuration, directory validation, and stage checks."""
import argparse
from dataclasses import dataclass
import json
import math
import platform
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
HEATMAP_DIR = "step1_3_output_HighRecallHeatmap"
TYPES = {"coronary": "angiography", "fundus": "fundus", "auto": "auto"}


@dataclass(frozen=True)
class Dataset:
    name: str
    profile: str
    source: Path
    output: Path
    preview: Path

    @property
    def cache(self):
        return self.output / "step1_1_output_preprocess"

    @property
    def jerman(self):
        return self.output / "step1_2_output_HighDiceJerman"

    @property
    def heatmap(self):
        return self.output / HEATMAP_DIR

    @property
    def features(self):
        return self.output / "step1_5_output_StructuralFeature"

    def is_empty(self):
        """Ignore repository placeholders and empty subdirectories."""
        if self.source.exists() and not self.source.is_dir():
            raise NotADirectoryError(self.source)
        ignored = {".gitkeep", ".gitignore", ".DS_Store"}
        return not any(p.is_file() and p.name not in ignored for p in self.source.rglob("*"))


def settings(path, selected=None):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    def relative(value):
        p = Path(value)
        if p.anchor or not value:
            raise ValueError(f"Expected a path relative to the YAML file, got {value!r}")
        return (path.parent / p).resolve()

    if not isinstance(cfg["workers"], int) or cfg["workers"] < 1:
        raise ValueError("workers must be a positive integer")
    p, h, r = (cfg[k] for k in ("preprocess", "high_dice", "high_recall"))
    if not (0 <= p["percentile"] <= 100 and 0 <= p["floor_factor"] <= 1
            and 0 < p["exposure_median"] < 1):
        raise ValueError("Preprocessing parameters are out of range")
    if not (h["sigmas"] and all(math.isfinite(s) and s > 0 for s in h["sigmas"])
            and .5 <= h["tau"] <= 1):
        raise ValueError("Check the high_dice settings")
    if not (math.isfinite(r["area_scale"]) and r["area_scale"] > 0 and
            all(0 < r["allowance"][key] <= 1 for key in ("coronary", "fundus"))):
        raise ValueError("Check the high_recall settings")
    preview = cfg["visualization"]
    if not preview or Path(preview).name != preview or preview in (".", ".."):
        raise ValueError("visualization must name a subdirectory of each output directory")
    groups = []
    for name, item in cfg["datasets"].items():
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid dataset name {name}")
        kind = item["type"]
        if kind not in TYPES:
            raise ValueError(f"Set type to coronary, fundus, or auto for {name}")
        output = relative(item["output"])
        folder = (output / preview).resolve()
        group = Dataset(name, TYPES[kind], relative(item["input"]), output, folder)
        if folder.parent != output or folder in (group.cache, group.jerman, group.heatmap, group.features):
            raise ValueError(f"Invalid preview directory or conflict with another output directory at {folder}")
        groups.append(group)
    paths = [g.output for g in groups]
    for i, folder in enumerate(paths):
        for other in paths[:i] + [g.source for g in groups]:
            if folder.is_relative_to(other) or other.is_relative_to(folder):
                raise ValueError(f"Input and output directories must not overlap. Check {folder} and {other}")
    if selected:
        groups = [g for g in groups if g.name == selected]
    if not groups:
        raise ValueError(f"Dataset {selected!r} was not found")
    return cfg, groups


def cli(description, *, select_step=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml", help="Configuration file")
    parser.add_argument("--dataset", help="Process only the named dataset from the YAML file")
    if select_step:
        parser.add_argument("--step", type=int, choices=range(1, 6),
                            help="Run all stages by default. Select 1 for preprocessing, 2 for segmentation, 3 for heatmaps and the gallery, 4 for the gallery only, or 5 for Hessian features.")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cfg, groups = settings(args.config, args.dataset)
    active = []
    for group in groups:
        if cfg["datasets"][group.name].get("optional", False) and group.is_empty():
            group.output.mkdir(parents=True, exist_ok=True)
            print(f"{group.name} | Empty input, skipping -> {group.output}")
            continue
        active.append(group)
    return cfg, active, args.step if select_step else None


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def versions():
    import numpy as np
    import scipy

    return dict(python=platform.python_version(), numpy=np.__version__,
                opencv=cv2.__version__, scipy=scipy.__version__)


def prepared_stems(group, cfg):
    path = group.cache / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing preprocessed data for {group.name}. Run python step1_main.py --step 1 first")
    record = read_json(path)
    if (record["type"] != group.profile or record["preprocess"] != cfg["preprocess"]
            or record["input"] != cfg["datasets"][group.name]["input"]):
        raise ValueError(f"The input, modality, or preprocessing settings for {group.name} changed. Rerun Step 1.1")
    return record["images"]
