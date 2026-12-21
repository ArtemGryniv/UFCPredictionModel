"""Hand-check the opponent and fighter clocks independently of the feature definitions."""
import unittest

import pandas as pd

from training.adjusted_history import build_adjusted_history
from training.aggregation import OPPONENT_FIELDS
from training.performance import CONTROL, GRAPPLING, KEYS, STRIKING, build_performance_history


def bout(number, day, a, b, first, second, seconds=300):
    rows = []
    for side, fighter, opponent, stats in [("A", a, b, first), ("B", b, a, second)]:
        landed, attempts, knockdowns, takedowns, shots, control = stats
        row = dict.fromkeys(STRIKING + GRAPPLING + CONTROL, 0)
        row.update(
            side=side, bout_id=number, event_date=pd.Timestamp(2020, 1, day),
            fighter_id=fighter, opponent_id=opponent, fight_seconds=seconds,
            stats_seconds=seconds, control_measured_seconds=seconds,
            sig_strikes_landed=landed, sig_strikes_attempted=attempts, knockdowns=knockdowns,
            takedowns_landed=takedowns, takedowns_attempted=shots, control_seconds=control,
        )
        rows.append(row)

    for row, other in [rows, rows[::-1]]:
        for target, source in OPPONENT_FIELDS.items():
            row[target] = other[source]
    return rows


def snapshots(rows):
    bouts = pd.DataFrame(rows)
    history = build_performance_history(bouts)
    adjusted = build_adjusted_history(bouts, history)
    indexed = adjusted.set_index(KEYS).sort_index()
    if not indexed.index.is_unique:
        raise AssertionError("Expected one row per fighter and date.")
    return indexed


ZERO = (0, 0, 0, 0, 0, 0)
PRIOR = bout(1, 1, 2, 3, (8, 20, 0, 1, 2, 30), (12, 20, 2, 3, 6, 90))
FOCUS = bout(2, 2, 1, 2, (15, 25, 2, 3, 4, 120), (5, 15, 0, 1, 4, 30))
NEXT = bout(3, 3, 1, 4, ZERO, ZERO)


class AdjustedHistoryTests(unittest.TestCase):
    def test_double_smoothing_against_specific_opponent(self):
        result = snapshots(PRIOR + FOCUS + NEXT)
        self.assertTrue(result.loc[(1, pd.Timestamp("2020-01-02"))].eq(0).all())
        self.assertTrue(result.loc[(2, pd.Timestamp("2020-01-02"))].eq(0).all())

        # Fighter 2 previously absorbed 12 and landed 8 in 300 seconds.
        # Population averages per 300 seconds are 10 strikes, 1 knockdown
        # and 60 seconds of control. Both pooled accuracies are 50%.
        expected = {
            "adjusted_sig_strikes_landed_per_min": 60 * (15 - (12 + 40) / 5) / 1500,
            "adjusted_sig_strikes_absorbed_per_min": 60 * ((8 + 40) / 5 - 5) / 1500,
            "adjusted_sig_strike_accuracy": (15 - 25 * (12 + 50) / 120) / 125,
            "adjusted_sig_strike_defense": (15 * (8 + 50) / 120 - 5) / 115,
            "adjusted_knockdowns_per_15": 900 * (2 - (2 + 4) / 5) / 1500,
            "adjusted_takedown_accuracy": (3 - 4 * (3 + 5) / 16) / 14,
            "adjusted_takedown_defense": (4 * (1 + 5) / 12 - 1) / 14,
            "adjusted_control_fraction": (120 - (90 + 240) / 5) / 1500,
        }
        actual = result.loc[(1, pd.Timestamp("2020-01-03"))]
        for field, value in expected.items():
            with self.subTest(field=field):
                self.assertAlmostEqual(actual[field], value)

    def test_same_day_population_isolation_and_exposure_weighting(self):
        extra = bout(4, 2, 1, 5, (6, 7, 0, 0, 0, 0), ZERO, seconds=60)
        future = bout(5, 4, 2, 3, (100, 120, 4, 5, 7, 200), ZERO)
        first = snapshots(PRIOR + FOCUS + extra + NEXT)
        changed = snapshots((PRIOR + FOCUS + extra + NEXT + future)[::-1])
        pd.testing.assert_frame_equal(first, changed.loc[first.index])
        self.assertTrue(first.loc[(1, pd.Timestamp("2020-01-02"))].eq(0).all())

        # Fighter 5 debuts, so the expected count is 2 strikes in 60 seconds.
        last = first.loc[(1, pd.Timestamp("2020-01-03"))]
        self.assertAlmostEqual(last.adjusted_sig_strikes_landed_per_min, 60 * (15 - 10.4 + 6 - 2) / 1560)
        self.assertAlmostEqual(last.adjusted_takedown_accuracy, 1 / 14)

    def test_missing_control_does_not_dilute_prior_control(self):
        unmeasured = bout(4, 2, 1, 5, ZERO, ZERO)
        for row in unmeasured:
            row.update(control_measured_seconds=0, control_seconds=None, opponent_control_seconds=None)
        key = (1, pd.Timestamp("2020-01-03"))
        prior = snapshots(PRIOR + FOCUS + NEXT).loc[key]
        current = snapshots(PRIOR + FOCUS + unmeasured + NEXT).loc[key]
        self.assertEqual(current.adjusted_control_fraction, prior.adjusted_control_fraction)
        self.assertLess(current.adjusted_sig_strikes_landed_per_min, prior.adjusted_sig_strikes_landed_per_min)

    def test_missing_rounds_leave_all_residuals_unchanged(self):
        missing = bout(4, 2, 1, 5, ZERO, ZERO)
        for row in missing:
            row.update(stats_seconds=0, control_measured_seconds=0)
            row.update(dict.fromkeys(STRIKING + GRAPPLING + CONTROL))
        key = (1, pd.Timestamp("2020-01-03"))
        prior = snapshots(PRIOR + FOCUS + NEXT).loc[key]
        current = snapshots(PRIOR + FOCUS + missing + NEXT).loc[key]
        pd.testing.assert_series_equal(current, prior)
