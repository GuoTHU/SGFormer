"""Test window, label, and mask alignment under grid shifts across multiple images in PhaseBatches."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from vesselseg.data.cached import PhaseBatches

SHAPE = (6, 6)


def two_cases(held=()):
    """Two 6×6 images. λ holds image IDs 1 and 2, Qx and Qy hold row and column indices, and labels encode their sum modulo 2."""
    rows, cols = np.indices(SHAPE, dtype=np.float32)
    cases = {}
    for number, cid in enumerate(("a", "b")):
        mask = np.ones(SHAPE, bool)
        mask[0, 0] = number > 0
        for y, x in held:
            mask[y, x] = False
        features = dict(
            lambda1=np.full((*SHAPE, 1), number + 1, np.float32),
            lambda2=np.full((*SHAPE, 1), number + 1, np.float32),
            qx=rows[..., None],
            qy=cols[..., None],
        )
        cases[cid] = dict(features=features, mask=mask, label=(rows + cols) % 2)
    return SimpleNamespace(cases=cases, patch_cfg=dict(sample_step=2, out_size=1, d_lambda=1, d_q=1))


def collect(patches, size=12):
    loader = PhaseBatches(patches, size, 5, "cpu", phase_seed=3)
    offsets, seen, aligned = [], set(), True
    for _ in range(4):
        batch = [torch.cat(part) for part in zip(*loader)]
        case_ids = batch[0][:, 0, 0, 0].long()
        rows, cols = batch[1][:, 0, 0, 0].long(), batch[1][:, 0, 0, 1].long()
        offsets.append({(int(r) % 2, int(c) % 2) for r, c in zip(rows, cols)})
        torch.testing.assert_close(batch[2][:, 0, 0], ((rows + cols) % 2).float())
        aligned &= bool(batch[3][:, 0, 0].all()) and bool((batch[0][:, 0, 0, 1] == case_ids).all())
        seen.update(zip(case_ids.tolist(), rows.tolist(), cols.tolist()))
    return offsets, seen, aligned


class PhaseBatchesTest(unittest.TestCase):
    def test_each_epoch_uses_one_grid_offset(self):
        offsets, _, _ = collect(two_cases())
        self.assertEqual([len(offset) for offset in offsets], [1] * 4)
        self.assertEqual(len(set().union(*offsets)), 4)

    def test_samples_align_across_cases(self):
        # Each epoch has enough samples to cover all valid centers for every grid offset.
        _, seen, aligned = collect(two_cases(), size=18)
        self.assertTrue(aligned)
        self.assertEqual({case for case, _, _ in seen}, {1, 2})
        self.assertNotIn((1, 0, 0), seen)
        self.assertIn((2, 0, 0), seen)

    def test_held_out_pixels_are_not_sampled(self):
        _, seen, _ = collect(two_cases(held=[(2, 2)]))
        self.assertNotIn((1, 2, 2), seen)
        self.assertNotIn((2, 2, 2), seen)

    def test_single_case_padding_keeps_targets_aligned(self):
        patches = two_cases()
        del patches.cases["b"]
        offsets, seen, aligned = collect(patches, size=15)
        self.assertTrue(aligned)
        self.assertEqual(len(seen), 35)
        self.assertEqual(len(set().union(*offsets)), 4)
