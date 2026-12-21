import json
import unittest
from datetime import date

import pandas as pd
from sqlalchemy.orm import Session

from database.expanded_snapshots import refresh_expanded_snapshots
from database.models import Bout, BoutFighter, Event, Fighter
from database.serving_snapshots import build_serving_catalog, serving_frame
from production_config import FEATURES
from training.adjusted_history import SPECS, build_adjusted_history
from training.expanded_snapshots import generate_expanded_snapshots
from training.performance import KEYS, build_performance_history
from training.smoothing import rate_inputs

if __package__:
    from .test_adjusted_history import PRIOR, FOCUS, NEXT
    from .test_database import TemporaryDatabase
else:
    from test_adjusted_history import PRIOR, FOCUS, NEXT
    from test_database import TemporaryDatabase


def sample():
    profiles = pd.DataFrame({
        "FIGHTER_KEY": [1, 2, 3], "DOB": pd.to_datetime(["1990-01-01"] * 3),
        "HEIGHT_IN": [71] * 3, "REACH_IN": [72] * 3,
    })
    bouts = pd.DataFrame(PRIOR + FOCUS)
    bouts["result"] = bouts.side.map({"A": "WIN", "B": "LOSS"})
    bouts["fight_id"] = bouts.bout_id.astype(str)
    bouts["method"] = "KO/TKO"
    snapshots = generate_expanded_snapshots(profiles, bouts)
    for field in ["as_of_date", "last_fight_date", "data_through"]:
        snapshots[field] = pd.to_datetime(snapshots[field])
    latest = snapshots.loc[snapshots.as_of_date == "2020-01-03"]
    priors = {field: 0.5 for field, *_ in rate_inputs(latest)}
    return bouts, latest, priors


class ServingSnapshotTests(unittest.TestCase):
    def test_cutoff_matches_fighter_next_day_and_applies_frozen_priors(self):
        bouts, latest, priors = sample()
        frame = serving_frame(latest, bouts, priors, as_of="2020-01-03")
        result = frame.loc[frame.fighter_id == 1].iloc[0]
        full = pd.DataFrame(PRIOR + FOCUS + NEXT)
        before_next = build_adjusted_history(full, build_performance_history(full)).set_index(KEYS)
        expected = before_next.loc[(1, pd.Timestamp("2020-01-03")), :]
        for field in SPECS:
            self.assertAlmostEqual(result["adjusted_" + field], expected["adjusted_" + field])
        self.assertEqual(result.prior_win_rate, 1)
        self.assertAlmostEqual(result.smoothed_prior_win_rate, (1 + 4 * 0.5) / 5)
        self.assertAlmostEqual(result.smoothed_sig_strike_accuracy, (15 + 100 * 0.5) / 125)

    def test_corrupt_or_partial_batch(self):
        bouts, latest, priors = sample()
        cutoff = "2020-01-03"
        for invalid in [latest.iloc[:-1], latest.assign(prior_appearances=0)]:
            with self.assertRaisesRegex(ValueError, "Missing or stale"):
                serving_frame(invalid, bouts, priors, as_of=cutoff)
        with self.assertRaisesRegex(ValueError, "priors"):
            serving_frame(latest, bouts, {}, as_of=cutoff)
        with self.assertRaisesRegex(ValueError, "cutoff"):
            build_adjusted_history(bouts, latest, as_of="2020-01-02")

    def test_explicit_cutoff_only_for_serving_or_evaluation(self):
        bouts, _, _ = sample()
        bouts.event_date += pd.DateOffset(years=6)
        history = build_performance_history(bouts)
        with self.assertRaisesRegex(ValueError, "Holdout"):
            build_adjusted_history(bouts, history)
        adjusted = build_adjusted_history(bouts, history, as_of="2026-01-03")
        self.assertEqual(len(adjusted), len(history) + 3)


class ServingSnapshotDatabaseTests(TemporaryDatabase):
    def test_serving_from_v2_without_v1(self):
        _, _, priors = sample()
        with self.engine.begin() as conn:
            event = Event(name="Test", event_date=date(2024, 1, 1), ufcstats_id="e"*16, event_url="event")
            bout = Bout(event=event, weight_class="Lightweight", outcome_type="DECISIVE",
                        method="KO/TKO", ending_round=1, ending_time_seconds=120,
                        time_format="3 Rnd (5-5-5)", ufcstats_id="b"*16, fight_url="fight")
            for side, result in [("A", "WIN"), ("B", "LOSS")]:
                fighter = Fighter(name=side, ufcstats_id=side.lower()*16, profile_url="profile/" + side)
                bout.participants.append(BoutFighter(fighter=fighter, side=side, result=result))
            with Session(conn) as session:
                session.add(bout)
                session.commit()
            refresh_expanded_snapshots(conn)
            catalog = build_serving_catalog(conn, priors)
        json.dumps(catalog, allow_nan=False)
        self.assertEqual(catalog["feature_as_of"], "2024-01-02")
        self.assertEqual(len(catalog["fighters"]), 2)
        fighter = catalog["fighters"][0]
        self.assertEqual(tuple(fighter["model_stats"]), FEATURES)
        self.assertEqual(fighter["performance"]["octagon_minutes"], 2)
        self.assertIsNone(fighter["performance"]["sig_strike_accuracy"])
        self.assertEqual(fighter["model_stats"]["sig_strike_accuracy"], 0.5)
