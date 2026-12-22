import unittest

import torch
from torch.nn import functional as F

from vesselseg.losses import VesselLoss


class LossTests(unittest.TestCase):
    def test_soft_labels_and_mask(self):
        logits = torch.tensor([-8.0, 0.1, 10.0, -1.0], requires_grad=True)
        labels = torch.tensor([0.7, 1.0, 0.0, 0.2])
        mask = torch.tensor([True, True, False, True])
        loss = VesselLoss(pos_weight=0.135, tail_neg=1.0)(logits, labels, mask)
        expected = F.binary_cross_entropy_with_logits(
            logits[mask], labels[mask], pos_weight=torch.tensor(0.135)
        )
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(logits.grad[2], 0)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_empty_mask(self):
        logits = torch.randn(2, 9, requires_grad=True)
        labels = torch.rand(2, 3, 3)
        loss = VesselLoss(0.135, 1.0)(logits, labels, torch.zeros_like(labels, dtype=torch.bool))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_negative_tail_only(self):
        logits = torch.tensor([-8.0, -1.0, 8.0], requires_grad=True)
        labels = torch.tensor([1.0, 0.0, 0.0])
        mask = torch.ones_like(logits, dtype=torch.bool)
        base = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=torch.tensor(0.135))
        robust = VesselLoss(pos_weight=0.135, tail_neg=1.0)(logits, labels, mask)
        original = torch.autograd.grad(base, logits)[0]
        modified = torch.autograd.grad(robust, logits)[0]
        torch.testing.assert_close(modified[:2], original[:2])
        torch.testing.assert_close(modified[2], original[2] / F.softplus(logits[2]))
