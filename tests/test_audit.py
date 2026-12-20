from datetime import date
import unittest

from training.audit import MEASURES, elapsed_rounds, history_coverage, measurement_errors, method_group


class AuditTests(unittest.TestCase):
    def test_duration_and_overtime(self):
        self.assertEqual(elapsed_rounds("3 Rnd (5-5-5)", 2, 74), [300, 74])
        self.assertEqual(elapsed_rounds("1 Rnd + OT (12-3)", 2, 42), [720, 42])
        self.assertEqual(elapsed_rounds("1 Rnd + 2OT (15-3-3)", 3, 0), [900, 180, 0])
        self.assertEqual(elapsed_rounds("No Time Limit", 1, 949), [949])

    def test_invalid_clocks_and_formats(self):
        for schedule, number, clock in [
            ("1 Rnd (10)", 1, 601), ("No Time Limit", 2, 5),
            ("3 Rnd (5-5)", 1, 50), ("unknown", 1, 20), (None, 1, 0),
        ]:
            self.assertIsNone(elapsed_rounds(schedule, number, clock))

    def test_measurement_checks(self):
        row = dict.fromkeys(MEASURES, 0)
        row["control_seconds"] = None
        self.assertEqual(measurement_errors(row), [])
        row.update(sig_strikes_landed=2, reversals=-1)
        self.assertEqual(set(measurement_errors(row)), {
            "significant_over_total_landed", "sig_strikes_over_attempts",
            "negative_reversals", "position_sum_mismatch_landed", "target_sum_mismatch_landed",
        })

    def test_same_day_and_non_decisive_history(self):
        coverage = history_coverage({
            date(2020, 1, 1): [([1, 2], "DRAW"), ([1, 3], "DECISIVE")],
            date(2020, 2, 1): [([1, 2], "DECISIVE")],
        })
        self.assertEqual(coverage["multi_bout_fighter_days"], 1)
        self.assertEqual(coverage["both_debut"], 1)
        self.assertEqual(coverage["any_debut"], 1)
        self.assertEqual(coverage["both_prior_1"], 0)
        self.assertEqual(coverage["appearances_prior_1"], 1)

    def test_distinguish_stoppages(self):
        self.assertEqual(method_group("TKO - Doctor's Stoppage"), "doctor_stoppage")
        self.assertEqual(method_group("DQ"), "disqualification")
        self.assertEqual(method_group("KO/TKO"), "ko_tko")
        self.assertEqual(method_group("Submission"), "submission")
