"""Check that data.prior_channels adds Step 1 maps only to both λ inputs and preserves the original inputs when disabled."""
import unittest

import numpy as np
import torch

from vesselseg.config import load_config
from vesselseg.data.cached import transform_square
from vesselseg.data.feature_loader import prepare_features
from vesselseg.models import build_model


class PriorChannelsTest(unittest.TestCase):
    def test_without_priors(self):
        cfg = load_config(overrides={"data.prior_channels": []})
        self.assertEqual(cfg["data"]["prior_channels"], [])
        model = build_model(cfg)
        self.assertEqual(model.encoder_lambda[0].in_features, 8)
        self.assertEqual(model.encoder_q[0].in_features, 8)

    def test_priors_join_lambda_branch_only(self):
        raw = dict(
            lambda1=np.zeros((4, 5, 3), np.float32),
            lambda2=np.ones((4, 5, 3), np.float32),
            qx=np.zeros((4, 5, 3), np.float32),
            qy=np.zeros((4, 5, 3), np.float32),
            prior=np.full((4, 5, 2), 0.5, np.float32),
        )
        out = prepare_features(raw, dict(context_radii=[1]))
        self.assertEqual(out["lambda1"].shape, (4, 5, 6))
        self.assertEqual(out["lambda2"].shape, (4, 5, 6))
        self.assertEqual(out["qx"].shape, (4, 5, 4))
        self.assertEqual(out["qy"].shape, (4, 5, 4))
        self.assertNotIn("prior", out)
        for key in ("lambda1", "lambda2"):
            np.testing.assert_array_equal(out[key][..., -2:], np.full((4, 5, 2), 0.5, np.float32))

    def test_model_input_width_follows_priors(self):
        cfg = load_config(overrides={"data.prior_channels": ["response", "heat"]})
        model = build_model(cfg)
        self.assertEqual(model.encoder_lambda[0].in_features, 12)
        self.assertEqual(model.encoder_q[0].in_features, 8)

    def test_invalid_names_are_rejected(self):
        for priors in (["response", "response"], ["nope"], "response"):
            with self.subTest(priors=priors), self.assertRaises(ValueError):
                load_config(overrides={"data.prior_channels": priors})

    def test_square_transform_leaves_priors_untouched(self):
        torch.manual_seed(0)
        x = torch.rand(2, 5, 5, 12)
        x[..., 4:6] = 0.5
        x[..., 10:12] = 0.5
        q = torch.rand(2, 3, 3, 8)
        out = transform_square([x, q, torch.ones(2, 3, 3, dtype=torch.bool)], [True, False, True])
        self.assertTrue(torch.equal(out[0], x.transpose(1, 2).flip(2)))
        self.assertTrue(torch.all(out[0][..., 4:6] == 0.5) and torch.all(out[0][..., 10:12] == 0.5))
        self.assertTrue(torch.equal(out[2], torch.ones(2, 3, 3, dtype=torch.bool).flip(2)))


if __name__ == "__main__":
    unittest.main()
