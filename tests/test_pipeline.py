"""Check stage selection, propagation of inference options, and empty inputs."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

import run_pipeline as pipeline


class PipelineTests(unittest.TestCase):
    def run_cli(self, *options):
        with patch.object(sys, "argv", ["run_pipeline.py", *options]), patch.object(
            pipeline, "run_stage"
        ) as stage:
            pipeline.main()
            return stage.call_args_list

    def test_independent_preprocessing(self):
        self.assertEqual(self.run_cli("--step", "1"), [call(pipeline.STEP1, "--dataset", "ARCADE")])

    def test_final_inference_reuses_weights(self):
        with patch.object(pipeline, "check_checkpoint") as check:
            calls = self.run_cli("--step", "2", "--skip-train", "--final")
        check.assert_called_once_with(False)
        self.assertEqual(
            calls,
            [
                call(
                    pipeline.STEP2,
                    "--dataset",
                    "ARCADE",
                    "--skip-train",
                    "--set",
                    "inference.step=1",
                    "--set",
                    "inference.views=8",
                )
            ],
        )

    def test_high_dice_without_reference_masks(self):
        with TemporaryDirectory() as tmp, patch.object(pipeline, "ROOT", Path(tmp)):
            calls = self.run_cli("--high-dice")
        self.assertEqual(calls[1], call(pipeline.STEP2, "--dataset", "ARCADE", "--high-dice"))
        self.assertEqual(calls[2], call(pipeline.STEP3, "--dataset", "ARCADE", "--high-dice"))

    def test_empty_mydata_skips_training_and_prediction(self):
        with patch("step1_preprocessing.jerman.config.Dataset.is_empty", return_value=True):
            calls = self.run_cli("--dataset", "mydata")
        self.assertEqual(calls, [call(pipeline.STEP1, "--dataset", "mydata")])
