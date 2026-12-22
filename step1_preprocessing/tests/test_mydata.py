"""Custom input directories and optional RoI masks."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import json

from jerman.config import ROOT
from step1_1_preprocess import read_input, save_png, stems_for
from step1_main import main


class MyDataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.config = base / "step1_preprocessing" / "config.yaml"
        self.config.parent.mkdir()
        self.config.write_bytes((ROOT / "config.yaml").read_bytes())
        self.data = base / "datasets" / "mydata"
        self.data.mkdir(parents=True)
        self.output = base / "datasets_pipeline_outputs" / "mydata"

    def run_step1(self, *args):
        argv = ["step1_main.py", "--config", str(self.config), "--dataset", "mydata", *args]
        with patch.object(sys, "argv", argv):
            main()

    def test_empty_and_placeholder(self):
        self.run_step1()
        self.assertEqual(list(self.output.iterdir()), [])
        (self.data / ".gitkeep").touch()
        for step in range(1, 6):
            self.run_step1("--step", str(step))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_png_without_roi(self):
        image = np.arange(256, dtype=np.uint8).reshape(16, 16)
        save_png(self.data / "patient_A.png", image)
        got, mask = read_input(self.data, "patient_A")
        np.testing.assert_array_equal(got, image)
        self.assertTrue(mask.all())
        self.run_step1("--step", "1")
        record = self.output / "step1_1_output_preprocess" / "config.json"
        self.assertEqual(json.loads(record.read_text())["images"], ["patient_A"])

    def test_paired_roi_is_required_if_folder_exists(self):
        for folder in ("Image_raw", "RoI"):
            (self.data / folder).mkdir()
        image = np.ones((8, 8), np.uint8)
        save_png(self.data / "Image_raw" / "sample.png", image)
        with self.assertRaises(FileNotFoundError):
            stems_for(self.data)
        mask = np.tri(8, dtype=np.uint8)
        save_png(self.data / "RoI" / "sample.png", mask)
        np.testing.assert_array_equal(read_input(self.data, "sample")[1], mask > 0)

    def test_mixed_case_png_and_changed_mask(self):
        from jerman.inputs import input_pairs, input_digest

        (self.data / "RoI").mkdir()
        image = np.arange(256, dtype=np.uint8).reshape(16, 16)
        save_png(self.data / "sample.PNG", image)
        mask = self.data / "RoI/sample.Png"
        save_png(mask, np.ones_like(image))
        self.assertEqual(stems_for(self.data), ["sample"])
        initial = input_digest(input_pairs(self.data))
        np.testing.assert_array_equal(read_input(self.data, "sample")[0], image)
        save_png(mask, np.tri(16, dtype=np.uint8))
        self.assertNotEqual(initial, input_digest(input_pairs(self.data)))
