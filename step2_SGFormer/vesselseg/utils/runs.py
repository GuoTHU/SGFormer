"""Manage run directories.

Directory layout
    step2_training/<model>_<experiment_name>/  Run group
        <timestamp>/                           One directory per training run
            best.pt / last.pt / history.csv / train.log / test/...
        latest.txt                             Latest run for evaluation and visualization
"""

from copy import deepcopy
from datetime import datetime
from pathlib import Path

import yaml

from ..config import DEFAULT_TRAINING_DIR, PROJECT_ROOT


def new_run_dir(cfg: dict) -> Path:
    """Create a separate directory for each run and update the latest pointer only after training succeeds."""
    group = Path(cfg["run"]["output_dir_abs"])
    run_dir = group / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def mark_complete(run_dir: Path):
    """Replace the pointer atomically using a temporary file in the same directory to avoid partial reads."""
    pointer = run_dir.parent / f".latest_{run_dir.name}.tmp"
    pointer.write_text(run_dir.name, encoding="utf-8")
    pointer.replace(run_dir.parent / "latest.txt")


def latest_run_dir(cfg: dict) -> Path:
    """Read the latest training directory from latest.txt and report missing runs."""
    group = Path(cfg["run"]["output_dir_abs"])
    pointer = group / "latest.txt"
    # Keep existing checkpoints usable when upgrading from the previous directory layout.
    if not pointer.exists() and group.parent == (PROJECT_ROOT / DEFAULT_TRAINING_DIR).resolve():
        previous = PROJECT_ROOT / "runs" / group.name
        if (previous / "latest.txt").is_file():
            group = previous
            pointer = group / "latest.txt"
    if not pointer.exists():
        raise FileNotFoundError(
            f"No trained model found in {group}. Run once without --skip-train to train a model."
        )
    name = pointer.read_text(encoding="utf-8").strip()
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"Invalid run directory name in {pointer}")
    run_dir = group / name
    if not run_dir.is_dir():
        raise FileNotFoundError(f"latest.txt points to a missing run directory {run_dir}")
    return run_dir


def save_config_snapshot(cfg: dict, run_dir: str | Path) -> Path:
    """Save a reusable configuration with relative paths and explicit training and test case lists."""
    snapshot = deepcopy(cfg)
    snapshot["run"].pop("output_dir_abs", None)
    for side in ("train", "test"):
        groups = {}
        for cid, dataset in cfg["data"][side]["cases"].items():
            groups.setdefault(dataset, []).append(cid)
        snapshot["data"][side] = groups
    path = Path(run_dir) / "config_used.yaml"
    path.write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path
