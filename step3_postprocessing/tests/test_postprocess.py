"""Regression tests for postprocessing without a dataset or GPU."""
import unittest

import numpy as np

from methods.postprocess import apply, Components, fill, initial, suppress_line


class FixedThresholdTests(unittest.TestCase):
    def test_threshold_and_prior(self):
        p = np.array([[0.49999997, 0.5, 0.46, 0.54]], np.float32)
        np.testing.assert_array_equal(apply(p), [[False, True, False, True]])
        hd = np.array([[0, 0, 0.14, 0]], np.float32)
        hr = np.array([[0.6, 0.6, 0.8, 0]], np.float32)
        np.testing.assert_array_equal(
            initial(p, hd, hr, source="vote", weight=0.1), [[False, True, True, False]]
        )

    def test_group_keeps_original_width(self):
        m = np.zeros((35, 35), bool)
        m[5:11, 2:8] = True
        m[5:11, 11:17] = True
        m[21:26, 23:28] = True
        kept = Components(m, gap=2).select(area=60)
        self.assertEqual(kept.sum(), 72)
        self.assertFalse((kept & ~m).any())
        self.assertFalse(kept[21:].any())

    def test_holes_boundary(self):
        m = np.ones((21, 21), bool)
        m[1:3, 3:5] = False
        m[:2, 13:15] = False
        m[10:14, 10:14] = False
        result = fill(m, 4)
        self.assertTrue(result[1:3, 3:5].all())
        self.assertFalse(result[:2, 13:15].any())
        self.assertFalse(result[10:14, 10:14].any())

    def test_line_and_crossing(self):
        m = np.zeros((256, 256), bool)
        m[126:131, 20:236] = True
        m[80:176, 125:132] = True
        got = suppress_line(m, span=0.6, coverage=0.7, band=2, margin=4)
        self.assertFalse(got[128, 52])
        self.assertTrue(got[128, 128])
        self.assertTrue(got[92, 128])
        self.assertFalse((got & ~m).any())

    def test_empty_and_binary(self):
        z = np.zeros((64, 64), np.float32)
        a = z.copy()
        a[10:54, 10:54] = 0.99
        for pre in ({}, {"clean": 10}, {"clean": 10, "line": {"span": 0.6}}):
            params = dict(pre=pre, group={"gap": 2}, select={"area": 300},
                          post={"op": "close_fill", "size": 10})
            self.assertFalse(apply(z, z, z, **params).any())
            np.testing.assert_array_equal(apply(a, **params), apply(a >= 0.5, **params))


if __name__ == "__main__":
    unittest.main()
