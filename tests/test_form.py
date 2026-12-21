import unittest

import pandas as pd

from training.form import FORM_COUNTS, build_form_history, form_rates
from training.performance import KEYS, build_performance_history

if __package__:
    from .test_performance import appearance
else:
    from test_performance import appearance


def fight(number, result="WIN", method="KO/TKO", day=None, **changes):
    day = day or pd.Timestamp("2021-01-01") + pd.Timedelta(days=number)
    return appearance(number, day, result=result, method=method, fight_id=str(number), **changes)


class FormTests(unittest.TestCase):
    def test_finish_methods_and_streaks(self):
        bouts = pd.DataFrame([
            fight(1), fight(2, "LOSS"), fight(3, "LOSS", "Submission"),
            fight(4, "LOSS", "TKO - Doctor's Stoppage"), fight(5, "WIN", "Submission"),
            fight(6, "WIN", "TKO - Doctor's Stoppage"), fight(7, "WIN", "DQ"),
            fight(8, "DRAW"), fight(9, "NO_CONTEST"),
        ])
        history = build_form_history(bouts.iloc[::-1], as_of="2021-02-01")
        self.assertTrue(history.loc[0, FORM_COUNTS].eq(0).all())
        self.assertEqual(history.loc[4, "loss_streak"], 3)
        last = history.iloc[-1]
        self.assertEqual(last.prior_fights, 7)
        self.assertEqual(last.prior_wins, 4)
        self.assertEqual(last.prior_losses, 3)
        self.assertEqual(last.win_streak, 3)
        self.assertEqual(last.loss_streak, 0)
        self.assertEqual(last.last_3_wins, 3)
        self.assertEqual(last.last_5_wins, 3)
        self.assertEqual(last.fights_last_365_days, 9)
        for category in ("ko", "submission", "doctor_stoppage"):
            self.assertEqual(last[f"{category}_wins"], 1)
            self.assertEqual(last[f"{category}_losses"], 1)

    def test_same_day_determinism_and_leakage(self):
        bouts = pd.DataFrame([
            fight(1), fight(2, "LOSS", day="2021-01-02"), fight(3),
        ])
        with self.assertWarnsRegex(UserWarning, "1 same-day"):
            history = build_form_history(bouts)
        self.assertEqual(history["prior_fights"].tolist(), [0, 2])
        self.assertEqual(history["loss_streak"].tolist(), [0, 1])
        bouts["bout_id"] = [42, 3, 5]
        bouts.loc[2, "result"] = "LOSS"
        with self.assertWarns(UserWarning):
            pd.testing.assert_frame_equal(history, build_form_history(bouts.iloc[::-1]))

    def test_activity_boundaries_and_cutoff(self):
        bouts = pd.DataFrame([
            fight(1, day="2020-12-31"), fight(2, day="2021-01-01"),
            fight(3, day="2021-12-31"), fight(4, day="2022-01-01"),
            fight(5, day="2022-01-02", fighter_id=2),
        ])
        history = build_form_history(bouts, as_of="2022-01-01")
        self.assertEqual(history["fighter_id"].tolist(), [1] * 4)
        self.assertEqual(history.iloc[-1].fights_last_365_days, 2)
        self.assertEqual(history.iloc[-1].prior_fights, 3)
        self.assertTrue(build_form_history(bouts, as_of="2020-12-31").empty)

    def test_generated_values_and_partial_windows(self):
        bouts = pd.DataFrame([
            fight(1, sig_strikes_landed=300),
            fight(2, "LOSS", "Submission", sig_strikes_absorbed=2),
            fight(3, "DRAW", sig_strikes_landed=12, takedowns_faced=4, takedowns_conceded=1),
            fight(4, "NO_CONTEST", stats_seconds=0, control_measured_seconds=0, sig_strikes_landed=None),
        ])
        form = build_form_history(bouts, as_of="2021-02-01")
        performance = build_performance_history(bouts, as_of="2021-02-01")
        history = form.merge(performance, on=KEYS, validate="one_to_one")
        history["age_years"] = [None, 29, 30, 31, 32]
        rates = form_rates(history)
        for field in ("age_squared_centered", "last_3_win_rate", "finish_rate",
                      "avg_fight_seconds", "last_3_sig_differential", "last_3_takedown_defense"):
            self.assertTrue(pd.isna(rates.loc[0, field]))
        self.assertEqual(rates.loc[1, "last_5_win_rate"], 1)
        last = rates.iloc[-1]
        self.assertEqual(last.age_squared_centered, 4)
        self.assertEqual(last.octagon_minutes, 20)
        self.assertEqual(last.avg_fight_seconds, 300)
        self.assertEqual(last.last_3_win_rate, 0.5)
        self.assertEqual(last.last_3_sig_differential, 1)
        self.assertEqual(last.last_3_takedown_defense, 0.75)
        self.assertEqual(last.finish_rate, 0.5)
        self.assertEqual(last.submission_loss_rate, 0.5)

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "cutoff"):
            build_form_history(pd.DataFrame([fight(1)]), as_of=pd.NaT)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_form_history(pd.DataFrame([fight(1), fight(1)]))
        with self.assertRaisesRegex(ValueError, "Missing recent"):
            build_form_history(pd.DataFrame([fight(1, sig_strikes_landed=None)]))
        with self.assertRaisesRegex(ValueError, "Unknown"):
            build_form_history(pd.DataFrame([fight(1, "UNKNOWN")]))
