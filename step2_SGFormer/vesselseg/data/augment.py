"""Apply the same Mixup weights to both inputs and their pseudo-labels."""

import numpy as np
import torch


class Mixup:
    def __init__(self, beta: float, seed: int):
        if not 0 <= beta <= 1:
            raise ValueError("The Mixup coefficient must be in [0, 1]")
        self.beta = beta
        self.rng = np.random.default_rng(seed + 888)

    def __call__(self, batch, samples):
        """Pair each patch with a random patch from the current grid and intersect their valid masks."""
        device = batch[0].device
        pairs = [(self.rng.uniform(0, self.beta), self.rng.integers(0, len(samples[0])))
                 for _ in range(len(batch[0]))]
        weights, partners = zip(*pairs)
        indices = torch.tensor(partners, device=device)
        lam = torch.tensor(weights, dtype=torch.float32, device=device)
        rest = torch.tensor([1.0 - w for w in weights], dtype=torch.float32, device=device)
        mixed = []
        for first, source in zip(batch, samples, strict=True):
            second = source.index_select(0, indices)
            if first.dtype == torch.bool:
                mixed.append(first & second)
            else:
                shape = (-1,) + (1,) * (first.ndim - 1)
                mixed.append(lam.view(shape) * first + rest.view(shape) * second)
        return mixed


def build_augment(spec: str, seed: int) -> Mixup | None:
    """Parse the train.aug setting."""
    spec = (spec or "").strip()
    if not spec or spec == "none":
        return None
    name, _, arg = spec.partition(":")
    if name == "mixup":
        return Mixup(float(arg or 0.2), seed)
    raise ValueError(f"Unknown train.aug={spec}. Choose none or mixup:beta")
