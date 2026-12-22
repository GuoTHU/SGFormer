import unittest
from types import SimpleNamespace

import numpy as np
import torch

from vesselseg.data.cached import PhaseBatches
from vesselseg.data.feature_loader import prepare_features


class ContextTests(unittest.TestCase):
    def test_axis_context(self):
        q = np.zeros((9, 9, 1), np.float32)
        q[4] = 1
        zeros = np.zeros_like(q)
        data = dict(context_radii=[2])
        a = prepare_features(dict(lambda1=zeros, lambda2=zeros, qx=q, qy=zeros), data)
        b = prepare_features(dict(lambda1=zeros, lambda2=zeros, qx=-q.transpose(1, 0, 2), qy=zeros), data)
        self.assertEqual(a["lambda1"][4, 4, 1], 1)
        self.assertEqual(a["lambda2"][4, 4, 1], 0)
        for key in a:
            np.testing.assert_allclose(a[key].transpose(1, 0, 2), b[key] * (-1 if key == "qx" else 1))

    def test_phase_masks_val_targets(self):
        shape = (19, 21)
        x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1
        f = dict(lambda1=x[..., None], lambda2=x[..., None], qx=x[..., None], qy=x[..., None])
        case = dict(features=f, mask=np.ones(shape, bool), label=x.copy())
        case["mask"][9:12, 9:12] = False
        case["mask"][:2, :2] = False
        patches = SimpleNamespace(
            cases={"a": case}, patch_cfg=dict(sample_step=5, out_size=3, d_lambda=5, d_q=3)
        )
        loader = PhaseBatches(patches, 12, 12, "cpu", phase_seed=42)
        phases = set()
        for _ in range(25):
            xl, q, y, valid = next(iter(loader))
            self.assertEqual(y.shape, (12, 3, 3))
            torch.testing.assert_close(xl[:, 1:4, 1:4, :], q)
            torch.testing.assert_close(y[valid], q[..., 0][valid])
            self.assertFalse(
                valid[torch.isin(q[..., 0], torch.from_numpy(x[9:12, 9:12]).contiguous())].any()
            )
            self.assertFalse(valid[torch.isin(q[..., 0], torch.from_numpy(x[:2, :2]).contiguous())].any())
            self.assertTrue((y[~valid] == 0).all())
            idx = q[:, 1, 1, 0].long() - 1
            phase = set(zip(((idx // 21) % 5).tolist(), ((idx % 21) % 5).tolist()))
            self.assertEqual(len(phase), 1)
            phases.update(phase)
        self.assertEqual(len(phases), 25)

    def test_lambda_normalization(self):
        x = np.ones((16, 16, 2), dtype=np.float32)
        inputs = dict(lambda1=-x, lambda2=0.15 * x, qx=x, qy=0 * x)
        scaled = prepare_features(inputs, dict(lambda_norm="half"))
        np.testing.assert_allclose(scaled["lambda2"], 0.15 * (0.5**0.5))
        self.assertIs(scaled["qx"], x)
        self.assertEqual(scaled["lambda1"].dtype, np.float32)
        np.testing.assert_allclose(inputs["lambda2"], 0.15)
        inputs["qx"] = 0 * x
        self.assertIs(prepare_features(inputs, dict(lambda_norm="half")), inputs)
