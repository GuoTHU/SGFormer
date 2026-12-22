"""Resolve the requested device on systems with or without a GPU."""

import torch


def resolve_device(cfg: dict) -> torch.device:
    """Return the configured device and fall back to CPU if CUDA is unavailable."""
    want = cfg["run"].get("device", "cpu")
    if str(want).startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(want)
