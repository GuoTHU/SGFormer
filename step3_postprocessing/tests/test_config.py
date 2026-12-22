"""Check the shared YAML settings and the batch command's method selection."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from methods.config import DEFAULT_CONFIG, load_config
from methods.predict_sgapl import segment
import step3_main


class ConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "config.yaml"
        self.data = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))

    def write_config(self):
        self.path.write_text(yaml.safe_dump(self.data), encoding="utf-8")

    def test_invalid_default_method(self):
        self.data["defaults"]["mydata"] = "unknown"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "mydata"):
            load_config(self.path)

    def test_invalid_core_weights(self):
        self.data["core"]["prior_weights"] = [0.5, 0.5, 0.5]
        self.write_config()
        with self.assertRaisesRegex(ValueError, "prior_weights"):
            load_config(self.path)

    def test_fusion_profile_uses_supplied_weights(self):
        self.data["sgapl"]["light"]["w"] = 0.0
        self.write_config()
        p = np.full((32, 32), 0.3, dtype=np.float32)
        s = np.ones_like(p, dtype=bool)
        self.assertTrue(segment(p, s).all())
        self.assertFalse(segment(p, s, config=load_config(self.path)).any())

    def test_command_line_overrides_dataset_default(self):
        self.data["defaults"]["mydata"] = "light"
        self.write_config()
        prob = self.root / "prob"
        prob.mkdir()
        np.save(prob / "image.npy", np.zeros((8, 8), dtype=np.float32))
        argv = ["step3_main.py", "--dataset", "mydata", "--prob-dir", str(prob), "--config", str(self.path)]
        for method, options in [("light", []), ("ridges", ["--method", "ridges"])]:
            out = self.root / method
            mask = np.ones((8, 8), dtype=bool)
            with patch.object(sys, "argv", argv + ["--out-dir", str(out)] + options), patch.object(
                step3_main, "predict", return_value=mask
            ) as predict:
                step3_main.main()
                self.assertEqual(predict.call_args.args[1], method)
                self.assertEqual(predict.call_args.kwargs["config"].defaults["mydata"], "light")
            np.testing.assert_array_equal(cv2.imread(str(out / "image.png"), -1), mask * 255)

    def test_latest_run_checks_complete_prediction_set(self):
        import json

        run = self.root / "step2_output_SGFormer" / "example"
        prob = run / "vis" / "test" / "prob"
        prob.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"cases": ["01", "03"]}), encoding="utf-8")
        (run.parent / "latest.txt").write_text(run.name, encoding="utf-8")
        np.save(prob / "01.npy", np.ones((8, 8), np.float32))
        self.assertEqual(step3_main.latest_prob_dir(self.root), prob)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            step3_main.verify_run(self.root, prob, "ARCADE")
        np.save(prob / "03.npy", np.ones((8, 8), np.float32))
        self.assertEqual(step3_main.verify_run(self.root, prob, "ARCADE")["cases"], ["01", "03"])

    def test_new_custom_inputs_require_new_predictions(self):
        import json

        run = self.root / "step2_output_SGFormer" / "example"
        prob = run / "vis" / "test" / "prob"
        prob.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"input_digest": "old"}), encoding="utf-8")
        with patch.object(step3_main, "check_custom_inputs", return_value=(["sample"], "new")):
            with self.assertRaisesRegex(ValueError, "Rerun Step 2"):
                step3_main.verify_run(self.root, prob, "mydata")

    def test_binary_mask_round_trip_without_overwriting(self):
        from methods.image_io import read_map, save_mask

        path = self.root / "vessel sample 01.png"
        mask = np.eye(16, dtype=bool)
        save_mask(path, mask)
        np.testing.assert_array_equal(read_map(path, mask.shape, binary=True), mask)
        with self.assertRaises(FileExistsError):
            save_mask(path, ~mask)

    def test_high_dice_reads_the_binary_mask_for_the_predicted_image(self):
        from methods.image_io import save_mask

        prob = self.root / "07.npy"
        np.save(prob, np.zeros((8, 8), np.float32))
        folder = self.root / "datasets_pipeline_outputs/ARCADE/step1_2_output_HighDiceJerman"
        mask = np.eye(8, dtype=bool)
        save_mask(folder / "binary/07.png", mask)
        with patch.object(step3_main, "ROOT", self.root), patch.object(step3_main, "segment") as segment:
            step3_main.predict(prob, "light", high_dice=True)
            np.testing.assert_array_equal(segment.call_args.args[1], mask)
            with self.assertRaisesRegex(FileNotFoundError, "--high-dice"):
                step3_main.predict(prob, "light")
