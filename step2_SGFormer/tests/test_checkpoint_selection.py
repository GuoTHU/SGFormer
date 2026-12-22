import tempfile
import unittest

import torch

from scripts.test import load_members
from vesselseg.config import load_config
from vesselseg.models import build_model
from vesselseg.utils.runs import mark_complete, new_run_dir, save_config_snapshot


class TestCheckpointSelection(unittest.TestCase):
    def test_latest_uses_current_inference_with_saved_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(
                overrides={
                    "run.output_dir": tmp,
                    "run.device": "cpu",
                    "inference.checkpoint": "last.pt",
                    "inference.step": 3,
                    "inference.views": 1,
                }
            )
            saved = load_config(
                overrides={
                    "run.output_dir": tmp,
                    "run.device": "cpu",
                    "data.sigmas": [1, 2],
                    "inference.step": 1,
                    "inference.views": 8,
                }
            )
            run = new_run_dir(saved)
            save_config_snapshot(saved, run)
            state = build_model(saved).state_dict()
            for name, epoch in (("last.pt", 200), ("best.pt", 185)):
                torch.save({"model": state, "epoch": epoch}, run / name)
            mark_complete(run)

            _, [(_, member)], [meta], _ = load_members(cfg=cfg)
            self.assertEqual(meta["epoch"], 200)
            self.assertEqual(member["data"]["sigmas"], [1, 2])
            self.assertEqual((member["inference"]["step"], member["inference"]["views"]), (3, 1))

            _, [(_, replay)], [meta], _ = load_members([run / "best.pt"], cfg)
            self.assertEqual(meta["epoch"], 185)
            self.assertEqual((replay["inference"]["step"], replay["inference"]["views"]), (1, 8))

    def test_invalid_selection(self):
        with self.assertRaisesRegex(ValueError, "inference.checkpoint"):
            load_config(overrides={"inference.checkpoint": "unknown.pt"})

    def test_high_dice_uses_step_1_binary_masks_and_a_separate_checkpoint(self):
        from pathlib import Path
        from vesselseg.data.feature_loader import _label_path

        default = load_config()
        automatic = load_config(overrides={"data.training_target": "step1_2"})
        self.assertNotEqual(default["run"]["output_dir_abs"], automatic["run"]["output_dir_abs"])
        self.assertEqual(_label_path(default["data"]["train"], "ARCADE", "02").name, "2_fake_label.png")
        train = automatic["data"]["train"]
        expected = Path(train["root"]) / "ARCADE/step1_2_output_HighDiceJerman/binary/02.png"
        self.assertEqual(_label_path(train, "ARCADE", "02"), expected)
        self.assertNotIn("02", automatic["data"]["test"]["cases"])
        with self.assertRaisesRegex(ValueError, "training_target"):
            load_config(overrides={"data.training_target": "manual"})
        with self.assertRaisesRegex(ValueError, "Unknown training target"):
            _label_path({**train, "target": "invalid"}, "ARCADE", "02")

    def test_existing_model_is_found_until_new_training_succeeds(self):
        from pathlib import Path
        from unittest.mock import patch
        from vesselseg.utils import runs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "step2_SGFormer"
            old = root / "runs" / "v2_sgformer" / "first"
            old.mkdir(parents=True)
            mark_complete(old)
            with patch.object(runs, "PROJECT_ROOT", root):
                target = (root / runs.DEFAULT_TRAINING_DIR / "v2_sgformer").resolve()
                settings = {"run": {"output_dir_abs": str(target)}}
                self.assertEqual(runs.latest_run_dir(settings), old)
                latest = new_run_dir(settings)
                self.assertEqual(runs.latest_run_dir(settings), old)
                mark_complete(latest)
                self.assertEqual(runs.latest_run_dir(settings), latest)
