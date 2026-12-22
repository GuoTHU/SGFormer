"""Test SGA_PL postprocessing without reading test annotations."""
import unittest

import cv2
import numpy as np

from methods.predict_sgapl import segment
from methods.pseudo import Fusion
from methods.ridges import Segment, matched, erase, segments


class TestSGA(unittest.TestCase):
    def test_both_sides_and_gate(self):
        p = np.zeros((11, 11), np.float32)
        p[5, 6:9] = 0.8
        s = np.zeros_like(p, dtype=bool)
        s[5, 4:6] = True
        a = Fusion(p, s, p >= 0.5)
        self.assertFalse(a.predict("gate").any())
        self.assertEqual(np.count_nonzero(a.predict("gate", r=1)), 1)
        self.assertEqual(np.count_nonzero(a.predict("both", r=1)), 2)

    def test_growth(self):
        p = np.full((13, 13), 0.5, np.float32)
        s = np.zeros_like(p, dtype=bool)
        s[6, 6] = True
        a = Fusion(p, s)
        q = a.diffuse("network", 2)
        self.assertEqual(q[6, 6], 1)
        self.assertEqual(q[6, 7], 0.5)
        self.assertEqual(q[6, 8], 0.25)
        self.assertEqual(q[6, 9], 0)
        self.assertEqual(q[7, 7], 0.5)

    def test_light_formula(self):
        rng = np.random.default_rng(42)
        p = rng.random((63, 63), dtype=np.float32)
        s = (rng.random((63, 63)) > 0.85).astype(np.float32)
        g = cv2.GaussianBlur(s, (0, 0), 3)
        q = s.copy()
        for _ in range(4):
            q = np.maximum(q, cv2.dilate(q, None) * p)
        expected = 0.5 * p + 0.2 * s + 0.2 * g + 0.1 * q
        got = segment(p, s)
        np.testing.assert_array_equal(got, expected >= 0.5)
        np.testing.assert_array_equal(segment(p, s * 255), got)

    def test_responds_to_pseudo(self):
        p = np.full((24, 24), 0.25, np.float32)
        self.assertFalse(segment(p, np.zeros_like(p)).any())
        self.assertTrue(segment(p, np.ones_like(p)).all())
        with self.assertRaises(ValueError):
            segment(p, p[:10])
        with self.assertRaises(ValueError):
            segment(p, p, "full")

    def test_empty_and_protected(self):
        m = np.zeros((64, 64), bool)
        hd = np.zeros(m.shape, np.float32)
        self.assertFalse(segments(m, hd, hd))
        m[30:33, :] = True
        hd[31, 30] = 1.0
        proposals = [Segment(180, 0.7, 50, 90, 0.6, 0.5, np.array([[30, 31], [45, 31]]))]
        ids = matched(proposals)
        self.assertEqual(ids, (0,))
        self.assertFalse(matched(proposals, outside=100))
        out = erase(m, hd, proposals, ids, protect=0.75)
        self.assertTrue(out[31, 30])
        self.assertFalse(out[31, 45])
        self.assertFalse((out & ~m).any())


if __name__ == "__main__":
    unittest.main()
