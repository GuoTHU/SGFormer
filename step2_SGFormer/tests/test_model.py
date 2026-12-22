import unittest

import torch

from vesselseg.config import load_config
from vesselseg.models import build_model


class ModelTests(unittest.TestCase):
    def test_default_encoders_and_output(self):
        model = build_model(load_config())
        self.assertEqual(model.encoder_lambda[0].in_features, 12)
        self.assertEqual(model.encoder_q[0].in_features, 8)
        self.assertEqual((len(model.attn_l.layers), len(model.attn_q.layers), len(model.cross)), (4, 4, 1))
        expected = [6, 7, 8, 11, 12, 13, 16, 17, 18]
        self.assertEqual(model.idx_lambda.tolist(), expected)
        self.assertEqual(model.idx_q.tolist(), expected)
        logits = model(torch.randn(2, 5, 5, 12), torch.randn(2, 5, 5, 8))
        self.assertEqual(tuple(logits.shape), (2, 9))
        logits.sum().backward()
        for name, param in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())

    def test_depths_and_separate_windows(self):
        cfg = load_config(
            overrides={
                "model.transformer_layers": 3,
                "model.v2.cross_layers": 2,
                "patch.d_lambda": 7,
                "patch.d_q": 3,
            }
        )
        model = build_model(cfg)
        self.assertEqual((len(model.attn_l.layers), len(model.attn_q.layers), len(model.cross)), (3, 3, 2))
        logits = model(torch.rand(2, 7, 7, 12), torch.rand(2, 3, 3, 8))
        self.assertEqual(tuple(logits.shape), (2, 9))
