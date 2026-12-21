import unittest

from training.adjusted_striking import STRIKING


class AdjustedStrikingTests(unittest.TestCase):
    def test_five_minutes_against_ten_minutes_of_opponent_history(self):
        bout = {
            "stats_seconds": 300,
            "sig_strikes_landed": 25, "sig_strikes_attempted": 50,
            "sig_strikes_absorbed": 12, "sig_strikes_faced": 40,
            "knockdowns": 1,
        }
        opponent = {
            "stats_seconds": 600,
            "sig_strikes_landed": 32, "sig_strikes_attempted": 80,
            "sig_strikes_absorbed": 42, "sig_strikes_faced": 120,
            "knockdowns_suffered": 1,
        }
        expected = {
            "sig_strikes_landed_per_min": 5 - 4.2,
            "sig_strikes_absorbed_per_min": 3.2 - 2.4,
            "sig_strike_accuracy": 0.50 - 0.35,
            "sig_strike_defense": 0.40 - 0.30,
            "knockdowns_per_15": 3 - 1.5,
        }
        self.assertEqual(STRIKING.keys(), expected.keys())
        for name, spec in STRIKING.items():
            with self.subTest(name=name):
                count, exposure, prior_count, prior_exposure, scale, direction, unit = spec
                actual = bout[count] / bout[exposure]
                prior = opponent[prior_count] / opponent[prior_exposure]
                self.assertAlmostEqual(direction * scale * (actual - prior), expected[name])
                self.assertEqual(unit, "seconds" if exposure == "stats_seconds" else "strike_attempts")

    def test_zero_strikes_faced_excludes_defense_rate_only(self):
        bout = {"stats_seconds": 180, "sig_strikes_attempted": 20, "sig_strikes_faced": 0}
        unavailable = [name for name, spec in STRIKING.items() if not bout[spec[1]]]
        self.assertEqual(unavailable, ["sig_strike_defense"])
