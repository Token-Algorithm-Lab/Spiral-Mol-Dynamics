"""Focused tests for FcRn pocket trajectory feature helpers."""

import math
import unittest

from analyze_fcrn_pocket_trajectory import (
    centroid_distance_A,
    finite_summary,
    residue_code,
    residue_label,
)


class PocketAnalysisTests(unittest.TestCase):
    def test_residue_label_normalizes_three_letter_names(self):
        self.assertEqual(residue_label("FcRn", "TRP", 29), "FcRn:W29")
        self.assertEqual(residue_label("B2M", "HIE", "51"), "B2M:H51")

    def test_centroid_distance_reports_angstroms(self):
        xyz = [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.4, 0.0]]
        self.assertAlmostEqual(centroid_distance_A(xyz, [0, 1], [2]), math.sqrt(0.01 + 0.16) * 10.0)

    def test_finite_summary_ignores_nan(self):
        summary = finite_summary([1.0, float("nan"), 3.0])
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["min"], 1.0)
        self.assertEqual(summary["max"], 3.0)

    def test_unknown_residue_code_stays_readable(self):
        self.assertEqual(residue_code("MSE"), "MSE")


if __name__ == "__main__":
    unittest.main()
