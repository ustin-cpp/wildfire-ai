import sys
import unittest
from pathlib import Path
import tempfile
import csv
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wildfire.rle import encode, decode
from wildfire.postprocess import burn_mask, classify
from wildfire.submission import validate


class RLETests(unittest.TestCase):
    def test_row_major_edges_and_empty(self):
        a = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
        self.assertEqual(encode(a), "1 2 5 2")
        np.testing.assert_array_equal(decode("1 2 5 2", a.shape), a)
        self.assertEqual(encode(np.zeros((2, 3))), "")
        self.assertEqual(encode(np.ones((2, 3))), "1 6")

    def test_bad_runs(self):
        for value in ["NaN", "0 1", "1 0", "1", "1 2 3 1", "1 3 2 1", "6 2", "01 1", "1  2", None]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                decode(value, (2, 3))

    def test_random_roundtrip(self):
        rng = np.random.default_rng(75)
        for _ in range(30):
            a = rng.integers(0, 2, size=(17, 19), dtype=np.uint8)
            np.testing.assert_array_equal(decode(encode(a), a.shape), a)


class BSRuleTests(unittest.TestCase):
    def test_size_boundary_and_diagonal_connectivity(self):
        # A component of exactly 125 pixels must survive; 124 must not.
        p = np.zeros((20 * 20, 4), dtype=np.float32)
        p[:, 0] = 1
        p[:125] = [.05, .35, .5, .1]
        self.assertEqual(int(burn_mask(p, (20, 20), .85).sum()), 125)
        p[124] = [1, 0, 0, 0]
        self.assertEqual(int(burn_mask(p, (20, 20), .85).sum()), 0)
        p[:] = [1, 0, 0, 0]
        p[0] = p[21] = [.05, .35, .5, .1]
        self.assertEqual(int(burn_mask(p, (20, 20), .85, 2).sum()), 2)

    def test_severity_weights_and_background(self):
        p = np.array([[.05, .4, .45, .1], [.05, .2, .45, .3], [.05, .1, .2, .65], [.9, .05, .03, .02]], np.float32)
        config = dict(threshold=.85, minimum_component_pixels=1, severity_weights=[2, 1.5, 1])
        np.testing.assert_array_equal(classify(p, (2, 2), config), [[1, 2], [3, 0]])


class SubmissionTests(unittest.TestCase):
    def test_class_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "submission.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["chip_id", "class_id", "rle"])
                writer.writerows([["BS_x", 1, "1 1"], ["BS_x", 2, "1 1"], ["BS_x", 3, ""]])
            meta = {"BS_x": dict(height=2, width=2, kind="bs")}
            with self.assertRaises(ValueError):
                validate(path, meta, [("BS_x", k) for k in [1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
