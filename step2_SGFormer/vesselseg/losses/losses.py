"""Masked log-BCE for the SGFormer training targets."""

import torch
from torch import nn
from torch.nn import functional as F


class VesselLoss(nn.Module):
    """Weight positive targets and soften the negative loss above the cutoff."""

    def __init__(self, pos_weight: float, tail_neg: float):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self.tail_neg = tail_neg

    def forward(self, logits, targets, valid):
        mask = valid.reshape(-1).bool()
        if not mask.any():
            return logits.sum() * 0.0
        scores = logits.reshape(-1)[mask]
        labels = targets.reshape(-1)[mask].float()
        positive = F.softplus(-scores)
        negative = F.softplus(scores)
        excess = (negative - self.tail_neg).relu()
        negative = (negative - excess) + excess.log1p()
        return (self.pos_weight * labels * positive + (1 - labels) * negative).mean()
