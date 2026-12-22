"""Test region-based inference at 0.5 and connected components without a dataset."""
import unittest
from dataclasses import replace

import numpy as np
from methods.config import load_config
from methods.predict_adaptive import Signals, clean, infer, protect_core


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((64, 64), dtype=np.float32)
        self.s = np.zeros_like(self.p, dtype=bool)

    def test_only_dense_interior_protected(self):
        s = self.s.copy()
        s[10:50, 10:50] = True
        s[5, 2:50] = True
        score = self.p.copy()
        score[32, 32] = 0.95
        q = protect_core(score, np.full_like(score, 0.3), s)
        self.assertGreaterEqual(q[20, 20], 0.5)
        self.assertEqual(q[5, 20], 0)
        self.assertEqual(q[10, 10], 0)
        self.assertTrue((q >= score).all())
        np.testing.assert_array_equal(q[~s], score[~s])

    def test_protection_is_optional(self):
        s = self.s.copy()
        s[5:59, 5:59] = True
        p = np.full_like(self.p, 0.25)
        x = self.p
        old = infer(p, s, x, x, x)
        np.testing.assert_array_equal(old, infer(p, s, x, x, x, protect=False))
        updated = infer(p, s, x, x, x, protect=True)
        self.assertFalse(old[32, 32])
        self.assertTrue(updated[32, 32])

    def test_flat_fields(self):
        for value in [0.0, 1.0]:
            x = np.full_like(self.p, value)
            fields = Signals(x, self.s, x, x, ~self.s)
            score = fields.scores()
            self.assertTrue(np.isfinite(score).all())
            self.assertTrue(((score >= 0) & (score <= 1)).all())
        self.assertFalse(infer(self.p, self.s, self.p, self.p, self.p).any())

    def test_partitions_and_distance(self):
        s = self.s.copy()
        s[:, 3:6] = True
        m = self.s.copy()
        m[:, 5:40] = True
        x = np.ones_like(self.p)
        scores = Signals(x, s, x, x, m).scores()
        self.assertTrue((scores[s] > 0).all())
        self.assertTrue((scores[~s & ~m] == 0).all())
        self.assertGreater(scores[20, 8], scores[20, 35])
        self.assertTrue((scores[s] == Signals(x, s, x, x, ~m).scores()[s]).all())

    def test_gap_groups_without_drawing(self):
        m = self.s.copy()
        m[18:24, 4:11] = True
        m[18:24, 14:21] = True
        m[50:53, 32:35] = True
        z = clean(m)
        self.assertEqual(z.sum(), 84)
        self.assertFalse(z[:, 11:14].any())
        self.assertFalse(clean(m, replace(load_config().adaptive, gap=0)).any())

    def test_fill_threshold(self):
        m = self.s.copy()
        m[10:50, 10:50] = True
        m[20:24, 20:25] = False
        m[34:38, 34:40] = False
        z = clean(m)
        self.assertTrue(z[21, 22])
        self.assertFalse(z[35, 35])
        self.assertFalse(clean(m, replace(load_config().adaptive, holes=10))[21, 22])

    def test_reject_bad_inputs(self):
        x = self.p
        for s in [x[:-1], x + 0.4]:
            with self.assertRaises(ValueError):
                infer(x, s, x, x, x)
        for a in [x[:-1], x + np.nan, x + 1.2, x.astype("uint16")]:
            with self.assertRaises(ValueError):
                infer(x, self.s, x, a, x)


if __name__ == "__main__":
    unittest.main()
