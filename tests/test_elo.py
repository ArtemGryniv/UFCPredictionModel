import unittest

import pandas as pd

from training.elo import build_elo_history


def bout(number, day, first, second, results=("WIN", "LOSS")):
    return [
        dict(bout_id=number, event_date=day, fighter_id=first, opponent_id=second, result=results[0]),
        dict(bout_id=number, event_date=day, fighter_id=second, opponent_id=first, result=results[1]),
    ]


class EloTests(unittest.TestCase):
    def test_debut_and_repeat_meeting_use_previous_ratings(self):
        bouts = pd.DataFrame([
            *bout(1, "2021-01-01", 1, 2),
            *bout(2, "2021-01-02", 1, 2),
        ])
        history = build_elo_history(bouts, as_of="2021-01-03")
        first = history.loc[history["fighter_id"] == 1]
        second = history.loc[history["fighter_id"] == 2]
        self.assertEqual(first["elo_rating"].tolist()[:2], [1500, 1516])
        self.assertEqual(second["elo_rating"].tolist()[:2], [1500, 1484])
        self.assertEqual(first["rated_opponents"].tolist(), [0, 1, 2])
        self.assertEqual(first["opponent_elo_sum"].tolist(), [0, 1500, 2984])
        self.assertEqual(second["opponent_elo_sum"].tolist(), [0, 1500, 3016])
        self.assertAlmostEqual(first.iloc[-1]["elo_rating"], 1530.5304984710244)
        self.assertAlmostEqual(first.iloc[-1]["elo_rating"] + second.iloc[-1]["elo_rating"], 3000)

    def test_upset_draw_and_no_contest(self):
        for results, expected in [
            (("LOSS", "WIN"), 1498.5304984710244),
            (("DRAW", "DRAW"), 1514.5304984710244),
            (("NO_CONTEST", "NO_CONTEST"), 1516),
        ]:
            with self.subTest(results=results):
                bouts = pd.DataFrame([
                    *bout(1, "2021-01-01", 1, 2),
                    *bout(2, "2021-01-02", 1, 2, results),
                ])
                history = build_elo_history(bouts, as_of="2021-01-03")
                first = history.loc[history["fighter_id"] == 1].iloc[-1]
                self.assertAlmostEqual(first["elo_rating"], expected)
                self.assertEqual(first["rated_opponents"], 2)
                self.assertEqual(first["opponent_elo_sum"], 2984)

    def test_same_day_bouts_use_frozen_ratings(self):
        bouts = pd.DataFrame([
            *bout(1, "2021-01-01 12:00", 1, 2),
            *bout(2, "2021-01-01 17:00", 1, 3),
        ])
        history = build_elo_history(bouts, as_of="2021-01-02")
        self.assertEqual(history["elo_rating"].tolist(), [1500, 1532, 1500, 1484, 1500, 1484])
        self.assertEqual(history["opponent_elo_sum"].tolist(), [0, 3000, 0, 1500, 0, 1500])
        reversed_history = build_elo_history(bouts.iloc[::-1], as_of="2021-01-02")
        pd.testing.assert_frame_equal(history, reversed_history)

    def test_cutoff_excludes_current_and_future_results(self):
        bouts = pd.DataFrame([
            *bout(2, "2021-01-02", 2, 1),
            *bout(3, "2021-01-03", 3, 1),
            *bout(1, "2021-01-01", 1, 2),
        ])
        history = build_elo_history(bouts, as_of="2021-01-02 23:59")
        self.assertEqual(history["elo_rating"].tolist(), [1500, 1516, 1500, 1484])
        bouts.loc[:1, "result"] = ["LOSS", "WIN"]
        full = build_elo_history(bouts)
        before = full.loc[full["as_of_date"] <= pd.Timestamp("2021-01-02")]
        pd.testing.assert_frame_equal(history, before.reset_index(drop=True))
        self.assertTrue(build_elo_history(bouts, as_of="2021-01-01").empty)
        with self.assertRaises(ValueError):
            build_elo_history(bouts, as_of=pd.NaT)

    def test_malformed_bouts_are_rejected(self):
        rows = bout(1, "2021-01-01", 1, 2)
        for malformed in [
            rows[:1], rows + rows, [rows[0], rows[0]],
            [rows[0], {**rows[1], "opponent_id": 4}],
            [rows[0], {**rows[1], "result": "WIN"}],
            [rows[0], {**rows[1], "event_date": "2021-01-02"}],
        ]:
            with self.subTest(rows=malformed), self.assertRaises(ValueError):
                build_elo_history(pd.DataFrame(malformed))
