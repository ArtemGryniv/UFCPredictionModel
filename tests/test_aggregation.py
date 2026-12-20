import unittest
from datetime import date

import pandas as pd

from ingestion.run import run_import
from training.aggregation import MEASURES, OPPONENT_FIELDS, aggregate_bout, build_fighter_bout_stats

if __package__:
    from .test_database import TemporaryDatabase
else:
    from test_database import TemporaryDatabase


def round_row(side, number, **overrides):
    row = dict.fromkeys(MEASURES, 0)
    row.update(
        bout_id=100, fight_id="a" * 16, event_id=1, event_date=date(2020, 1, 1),
        weight_class="Lightweight", outcome_type="DECISIVE", method="KO/TKO",
        time_format="3 Rnd (5-5-5)", ending_round=2, ending_time_seconds=42,
        fighter_id=1 if side == "A" else 2, side=side, result="WIN" if side == "A" else "LOSS",
        round_number=number,
    )
    row.update(overrides)
    return row


class AggregationTests(unittest.TestCase):
    def test_partial_final_round_and_opponents(self):
        rows = [
            round_row("B", 2, takedowns_attempted=1, control_seconds=12),
            round_row("A", 1, sig_strikes_landed=10, sig_strikes_attempted=21),
            round_row("B", 1, takedowns_attempted=3, takedowns_landed=2, control_seconds=60),
            round_row("A", 2, sig_strikes_landed=2, sig_strikes_attempted=3, knockdowns=1),
        ]
        a, b = aggregate_bout(rows)
        self.assertEqual((a["fight_seconds"], a["stats_seconds"], a["control_measured_seconds"]), (342, 342, 342))
        self.assertEqual((a["takedowns_faced"], a["takedowns_conceded"]), (4, 2))
        self.assertEqual((b["sig_strikes_absorbed"], b["sig_strikes_faced"]), (12, 24))
        self.assertEqual(b["knockdowns_suffered"], 1)
        self.assertEqual(a["opponent_control_seconds"], 72)
        self.assertEqual(a["control_seconds"], 0)

    def test_overtime_with_unmeasured_control(self):
        rows = [round_row(side, n, time_format="1 Rnd + OT (12-3)") for side in "AB" for n in (1, 2)]
        rows[0]["control_seconds"] = None
        rows[2]["control_seconds"] = 240
        for row in aggregate_bout(rows):
            self.assertEqual(row["stats_seconds"], 762)
            self.assertEqual(row["control_measured_seconds"], 42)
            self.assertEqual(row["control_seconds"], 0)

    def test_unpaired_and_incomplete_counts(self):
        for second in [[], [round_row("B", 2, takedowns_attempted=None)]]:
            rows = [round_row("A", 1), round_row("B", 1), round_row("A", 2, knockdowns=1), *second]
            a, b = aggregate_bout(rows)
            self.assertEqual(a["fight_seconds"], 342)
            self.assertEqual(b["stats_seconds"], 300)
            self.assertEqual(a["measured_rounds"], 1)
            self.assertEqual(a["knockdowns"], 0)

    def test_missing_rounds_keep_participants(self):
        for row in aggregate_bout([round_row("A", None), round_row("B", None)]):
            self.assertEqual(row["fight_seconds"], 342)
            self.assertEqual(row["stats_seconds"], 0)
            self.assertIsNone(row["takedowns_landed"])
            self.assertIsNone(row["opponent_control_seconds"])

    def test_invalid_input(self):
        for rows in [
            [round_row("A", 1)],
            [round_row("A", 1), round_row("B", 1, fighter_id=1)],
            [round_row("A", 1), round_row("B", 3)],
            [round_row("A", 1), round_row("B", 1), round_row("A", 1)],
            [round_row("A", 1, time_format="unknown"), round_row("B", 1)],
            [round_row("A", 2, control_seconds=30), round_row("B", 2, control_seconds=15)],
        ]:
            with self.assertRaises(ValueError):
                aggregate_bout(rows)


class DatabaseAggregationTests(TemporaryDatabase):
    def test_all_imported_participants_and_round_totals(self):
        run_import(self.engine)
        with self.engine.begin() as connection:
            connection.exec_driver_sql("SET TRANSACTION READ ONLY")
            frame = build_fighter_bout_stats(connection)
            sums = ", ".join(f"sum(r.{name}) AS {name}" for name in MEASURES)
            expected = pd.read_sql(f"""
                SELECT bf.bout_id, bf.fighter_id, {sums}
                FROM bout_fighters bf LEFT JOIN round_stats r USING (bout_id, fighter_id)
                GROUP BY bf.bout_id, bf.fighter_id
            """, connection)

        keys = ["bout_id", "fighter_id"]
        indexed = frame.set_index(keys)
        self.assertTrue(indexed.index.is_unique)
        self.assertTrue(frame.groupby("bout_id").size().eq(2).all())
        self.assertEqual(frame["stats_seconds"].eq(0).sum(), 46)
        self.assertEqual(frame["measured_rounds"].sum(), 41572)
        self.assertTrue((frame["control_measured_seconds"] <= frame["stats_seconds"]).all())
        self.assertTrue((frame["stats_seconds"] <= frame["fight_seconds"]).all())
        self.assertEqual(set(frame["outcome_type"]), {"DECISIVE", "DRAW", "NO_CONTEST"})
        pd.testing.assert_frame_equal(
            indexed[MEASURES].sort_index(),
            expected.set_index(keys).sort_index().astype("Int64"),
        )
        opponent_keys = pd.MultiIndex.from_frame(frame[["bout_id", "opponent_id"]])
        self.assertTrue(opponent_keys.isin(indexed.index).all())
        for field, source in OPPONENT_FIELDS.items():
            opponents = indexed[source].reindex(opponent_keys).reset_index(drop=True)
            pd.testing.assert_series_equal(frame[field], opponents, check_names=False)
