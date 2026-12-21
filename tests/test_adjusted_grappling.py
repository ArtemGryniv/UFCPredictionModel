import unittest

from training.adjusted_grappling import GRAPPLING


class AdjustedGrapplingTests(unittest.TestCase):
    def residual(self, field, bout, opponent):
        count, exposure, prior_count, prior_exposure, scale, sign, _ = GRAPPLING[field]
        actual = bout[count] / bout[exposure]
        expected = opponent[prior_count] / opponent[prior_exposure]
        return sign * scale * (actual - expected)

    def test_accuracy_compares_with_opponents_concession_rate(self):
        bout = {"takedowns_landed": 3, "takedowns_attempted": 5}
        opponent = {"takedowns_conceded": 4, "takedowns_faced": 10}
        self.assertAlmostEqual(self.residual("takedown_accuracy", bout, opponent), 0.2)
        self.assertEqual(GRAPPLING["takedown_accuracy"][-1], "takedown_attempts")

    def test_defense_rewards_allowing_fewer_takedowns_than_expected(self):
        bout = {"takedowns_conceded": 1, "takedowns_faced": 4}
        opponent = {"takedowns_landed": 6, "takedowns_attempted": 10}
        self.assertAlmostEqual(self.residual("takedown_defense", bout, opponent), 0.35)
        self.assertEqual(GRAPPLING["takedown_defense"][-1], "takedown_attempts")

    def test_control_uses_only_rounds_with_measured_control(self):
        bout = {"control_seconds": 60, "control_measured_seconds": 300, "stats_seconds": 600}
        opponent = {"opponent_control_seconds": 240, "control_measured_seconds": 600}
        self.assertAlmostEqual(self.residual("control_fraction", bout, opponent), -0.2)
        self.assertEqual(GRAPPLING["control_fraction"][-1], "seconds")
