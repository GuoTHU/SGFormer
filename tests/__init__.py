"""Collect the three standalone stage suites for python -m unittest."""

from pathlib import Path
import sys
import unittest


def load_tests(loader, tests, pattern):
    root = Path(__file__).resolve().parents[1]
    for name in ("step1_preprocessing", "step2_SGFormer", "step3_postprocessing"):
        stage = root / name
        sys.path.insert(0, str(stage))
        tests.addTests(unittest.TestLoader().discover(str(stage / "tests"), pattern or "test*.py"))
    tests.addTests(
        loader.discover(str(root / "tests"), pattern=pattern or "test*.py", top_level_dir=str(root))
    )
    return tests
