"""Run python -m unittest discover -s tests"""
import itertools
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from vesselseg.data.augment import build_augment
from vesselseg.data.cached import CachedBatches, transform_square
from vesselseg.data.feature_loader import scale_lambda


class CacheTests(unittest.TestCase):
    def test_cached_validation_matches_dataloader(self):
        ds = TensorDataset(
            torch.randn(11, 7, 7, 4),
            torch.randn(11, 3, 3, 4),
            torch.rand(11, 3, 3),
            torch.rand(11, 3, 3) > 0.1,
        )
        original = DataLoader(ds, batch_size=4, shuffle=False)
        cached = CachedBatches(ds, 4, "cpu")
        for _ in range(2):
            for a, b in zip(original, cached, strict=True):
                for x, y in zip(a, b, strict=True):
                    self.assertTrue(torch.equal(x, y))

    def test_mixup_shares_pairing_and_intersects_masks(self):
        values = torch.arange(11, dtype=torch.float32)
        samples = [
            values[:, None, None, None],
            (values + 4)[:, None, None, None],
            values[:, None, None],
            (values % 2 == 0)[:, None, None],
        ]
        mix = build_augment("mixup:0.1", seed=42)
        rng = np.random.default_rng(42 + 888)
        for start in (0, 4, 8):
            batch = [x[start : start + 4] for x in samples]
            mixed = mix(batch, samples)
            for i in range(len(batch[0])):
                weight = rng.uniform(0, 0.1)
                j = rng.integers(0, len(values))
                for k in range(3):
                    expected = weight * batch[k][i] + (1 - weight) * samples[k][j]
                    torch.testing.assert_close(mixed[k][i], expected)
                self.assertTrue(torch.equal(mixed[3][i], batch[3][i] & samples[3][j]))

    def test_direction_components(self):
        y = torch.arange(9).reshape(1, 3, 3)
        batch = [y[..., None], torch.stack((y, y + 10), -1), y, y > 4]
        for t, v, h in itertools.product([False, True], repeat=3):
            xl, q, label, valid = transform_square(batch, (t, v, h))
            self.assertTrue(torch.equal(xl.squeeze(-1), label))
            self.assertTrue(torch.equal(label > 4, valid))
            self.assertTrue(torch.equal(q[..., 0], -label if t else label))
            self.assertTrue(torch.equal(q[..., 1], (label + 10) * (-1 if v ^ h else 1)))
            inv = transform_square([xl, q, label, valid], (t, h, v) if t else (t, v, h))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(batch, inv)))

    def test_gain_preserves_source(self):
        features = dict(lambda1=torch.ones(3), lambda2=-torch.ones(3), qx=torch.ones(3))
        result = scale_lambda(features, 10.0)
        self.assertTrue(torch.all(result["lambda1"] == 10))
        self.assertTrue(torch.all(result["lambda2"] == -10))
        self.assertTrue(torch.all(features["lambda1"] == 1))
        self.assertIs(result["qx"], features["qx"])
