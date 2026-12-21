"""Check the published DVS comparison and the revised common-work analysis."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark_report import comparisons, incumbent_at, load_dataset, paired_rows, summarize_benchmark


class TestPhase2Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.by = load_dataset(ROOT / "results/benchmark", "dvs128")

    def test_original_dvs_sample_sd_coverage_and_two_holm_families(self):
        output = io.StringIO()
        with redirect_stdout(output):
            summarize_benchmark("DVS128 Gesture", self.data["checkpoint"], self.data["rows"][::-1])
        report = output.getvalue()
        self.assertIn("152485794.46 ± 5205364.46", report)
        self.assertIn("6/15 (40.0%) | 6/15 (40.0%) | 1/15 (6.7%)", report)
        self.assertIn("bo | main | 11/0/4 | 15 | -5511451.27 | 0.01149 | 0.0345 | 0.0575 | 0 | not estimable", report)
        self.assertIn("6 vs 1 discordant pairs; exact two-sided McNemar p = 0.125", report)

    def test_duplicate_missing_and_mixed_protocol_rows_fail_before_testing(self):
        rows = self.data["rows"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            paired_rows("dvs128", rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "expected seeds"):
            paired_rows("dvs128", rows[1:])
        with self.assertRaisesRegex(ValueError, "mixed protocols"):
            paired_rows("dvs128", [dict(rows[0], protocol_id="revised"), *rows[1:]])

    def test_matched_gradient_arm_enters_main_family_and_zero_differences_are_ties(self):
        # A synthetic tied control changes family size, not the original raw test.
        stats = comparisons({**self.by, "sg_threshold": self.by["afdc"]})
        self.assertEqual(stats["sg_threshold"]["wtl"], (0, 15, 0))
        self.assertEqual(stats["sg_threshold"]["nonzero"], 0)
        self.assertAlmostEqual(stats["bo"]["holm"], stats["bo"]["raw"] * 4)

    def test_revised_rows_cannot_hide_an_oversized_forward_in_a_matching_total(self):
        work = list(range(110, 68201, 110))
        methods = ("afdc", "standard_de", "pso", "bo", "sg_threshold", "penalty_de", "deb_no_pair", "theta_only")
        rows = [dict(self.data["rows"][0], method=m, seed=i, protocol_id="test", curve_forward_units=work,
                     forward_units=68200) for m in methods for i in range(15)]
        self.assertEqual(len(paired_rows("dvs128", rows)["sg_threshold"]), 15)
        # Same total but the third slot would consume 111 units against a cap of 110.
        rows[0]["curve_forward_units"] = [110, 219, *work[2:]]
        with self.assertRaisesRegex(ValueError, "invalid work ledger"):
            paired_rows("dvs128", rows)

    def test_work_sensitivity_retests_the_cutoff_not_terminal_scores(self):
        methods = ["afdc", "standard_de", "pso", "bo", "sg_threshold"]
        by = {m: [dict(curve_forward_units=[10, 20], curve_sop=[50, 50]) for _ in range(15)] for m in methods}
        for i, row in enumerate(by["bo"]):
            row["curve_sop"] = [51 + i, 49 - i]
        early = comparisons(by, 19)["bo"]
        self.assertEqual(early["wtl"], (15, 0, 0))
        self.assertAlmostEqual(early["holm"], early["raw"] * 4)
        self.assertEqual(comparisons(by, 20)["bo"]["wtl"], (0, 0, 15))

    def test_work_cutoff_uses_last_completed_score_not_future_improvement(self):
        row = {"curve_forward_units": [110, 175, 285], "curve_sop": [560, 510, 440]}
        self.assertEqual(incumbent_at(row, 284), 510)
        self.assertEqual(incumbent_at(row, 285), 440)
        with self.assertRaises(ValueError):
            incumbent_at(row, 109)


if __name__ == "__main__":
    unittest.main()
