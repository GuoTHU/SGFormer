import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import numpy as np
import torch

from vesselseg.config import load_config
from vesselseg.data.feature_loader import FEATURE_DIRS, load_features
from vesselseg.models import build_model


class TestVariableOutputs(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        dataset = self.root / "ARCADE"
        cache = dataset / "step1_1_output_preprocess"
        cache.mkdir(parents=True)
        shape = (36, 41)
        np.savez(cache / "02.npz", roi=np.ones(shape, dtype=bool))
        (dataset / "SGA_PL").mkdir()
        Image.fromarray(np.full(shape, 255, np.uint8)).save(dataset / "SGA_PL/2_fake_label.png")
        features = dataset / "step1_5_output_StructuralFeature"
        rng = np.random.default_rng(42)
        for folder in FEATURE_DIRS.values():
            path = features / f"{folder}_original_sigma1to3"
            path.mkdir(parents=True)
            np.save(path / "02.npy", rng.random((*shape, 3), dtype=np.float32))
        (features / "config.json").write_text(json.dumps({"max_sigma": 3}))

    def test_missing_scale_has_actionable_error(self):
        side = {"cases": {"02": "ARCADE"}, "root": str(self.root)}
        with self.assertRaisesRegex(ValueError, "max_sigma"):
            load_features(side, "02", [1, 4])

    def test_same_validation(self):
        from vesselseg.data.dataset import PatchDataset, fixed_pixel_split
        from vesselseg.engine.predictor import predict_image

        expected = None
        for n, step in [(3, 5), (1, 5), (5, 5), (7, 5), (9, 7), (11, 3)]:
            cfg = load_config(
                overrides={
                    "data.root": str(self.root),
                    "data.label_root": str(self.root),
                    "data.prior_channels": [],
                    "inference.views": 1,
                    "patch.out_size": n,
                    "patch.sample_step": step,
                    "patch.d_lambda": max(5, n),
                    "patch.d_q": max(3, n),
                    "inference.step": min(3, n),
                }
            )
            ds = PatchDataset(cfg)
            train, val = fixed_pixel_split(ds, 42)
            hold = val.cases["02"]["mask"]
            if expected is None:
                expected = hold
            np.testing.assert_array_equal(hold, expected)
            self.assertFalse(train.cases["02"]["mask"][hold].any())
            self.assertFalse(train.cases["02"]["label"][hold].any())
            self.assertEqual(int(hold.sum()), sum(int(val[i][3].sum()) for i in range(len(val))))
            # Pass raw multiscale features because predict_image adds context internally.
            features = load_features(cfg["data"]["train"], "02", cfg["data"]["sigmas"])
            raw = {k: a[:19, :20] for k, a in features.items()}
            result = predict_image(build_model(cfg).eval(), cfg, raw, "cpu")
            self.assertEqual(result.shape, (19, 20))
            self.assertTrue(np.isfinite(result).all())

    def test_view_inverse(self):
        from vesselseg.engine.predictor import predict_tiles

        class Scalar(torch.nn.Module):
            def forward(self, l, q):
                return l[:, 1:-1, 1:-1, 0].flatten(1)

        inp = [torch.randn(3, n, n, 8) for n in (5, 3)]
        ref = predict_tiles(Scalar(), inp, 3, 1)
        for views in [4, 8]:
            torch.testing.assert_close(predict_tiles(Scalar(), inp, 3, views), ref)
