"""Save and load model checkpoints."""

from pathlib import Path

import torch


def save_checkpoint(state: dict, save_dir: str | Path, filename: str = "best.pt") -> Path:
    """Save model, optimizer, epoch, and metrics to save_dir/filename."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / filename
    torch.save(state, path)
    return path


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: str = "cpu",
    expected_model_name: str | None = None,
) -> dict:
    """Load a checkpoint into the model, optionally restore the optimizer, and return the full state dictionary.

    Args:
        expected_model_name: Raise an error if the checkpoint specifies a different model name.
            Skip this check if the checkpoint has no model_name field.
    """
    ckpt = torch.load(path, map_location=device, weights_only=True)
    ckpt_name = ckpt.get("model_name")
    if expected_model_name and ckpt_name and ckpt_name != expected_model_name:
        raise RuntimeError(
            f"Checkpoint model {ckpt_name} differs from the configured model {expected_model_name}. "
            f"Use --checkpoint to select the corresponding weights"
        )
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt
