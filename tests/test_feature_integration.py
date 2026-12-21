import unittest

import pandas as pd

from training.elo import build_elo_history
from training.form import build_form_history, form_rates
from training.performance import KEYS, build_performance_history, performance_rates
from training.smoothing import RateSmoother

if __package__:
    from .test_performance import appearance
else:
    from test_performance import appearance


def histories(bouts, cutoff):
    history = build_performance_history(bouts, as_of=cutoff)
    for build in (build_form_history, build_elo_history):
        other = build(bouts, as_of=cutoff)
        pd.testing.assert_frame_equal(history[KEYS], other[KEYS], check_dtype=False)
        history = history.merge(other, on=KEYS, validate="one_to_one")
    return history


class FeatureIntegrationTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for number in range(1, 5):
            day = f"2024-0{number}-01"
            for fighter, result in [(1, "WIN"), (2, "LOSS")]:
                rows.append(appearance(
                    number, day, fighter_id=fighter, opponent_id=3 - fighter,
                    result=result, method="KO/TKO", sig_strikes_landed=3 - fighter,
                    sig_strikes_attempted=4, sig_strikes_absorbed=fighter, sig_strikes_faced=4,
                ))
        self.bouts = pd.DataFrame(rows)

    def test_shared_keys_and_smoothing(self):
        history = histories(self.bouts, "2024-05-01")
        self.assertEqual(len(history), 10)
        history["age_years"] = 28.0
        for rates in (performance_rates, form_rates):
            history = history.merge(rates(history), on=KEYS, validate="one_to_one")
        cutoff = "2024-04-01"
        train = history.loc[history.as_of_date < cutoff]
        smoothed = RateSmoother().fit(train, cutoff=cutoff).transform(history)
        pd.testing.assert_frame_equal(smoothed[history.columns], history)
        latest = smoothed.loc[smoothed.as_of_date == "2024-05-01"].iloc[0]
        self.assertEqual(latest.rated_opponents, 4)
        self.assertEqual(latest.ko_win_rate, 1)
        self.assertAlmostEqual(latest.smoothed_ko_win_rate, 5 / 6)
        self.assertAlmostEqual(latest.smoothed_sig_strike_accuracy, (8 + 50 * 3 / 8) / 66)

    def test_changing_current_and_future_results_preserves_history(self):
        original = histories(self.bouts, "2024-05-01")
        changed = self.bouts.copy()
        later = changed.bout_id >= 3
        changed.loc[later, "result"] = "DRAW"
        changed.loc[later, "sig_strikes_landed"] = 0
        revised = histories(changed, "2024-05-01")
        earlier = original.as_of_date <= "2024-03-01"
        pd.testing.assert_frame_equal(original[earlier], revised[earlier])
        self.assertFalse(original.equals(revised))
        at_cutoff = histories(changed, "2024-03-01")
        pd.testing.assert_frame_equal(original[earlier].reset_index(drop=True), at_cutoff)
