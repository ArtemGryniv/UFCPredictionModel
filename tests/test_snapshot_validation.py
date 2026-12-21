"""Check expanded snapshots against a small, hand-calculated PostgreSQL history."""
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.expanded_snapshots import refresh_expanded_snapshots
from database.models import (
    EXPANDED_VERSION, Bout, BoutFighter, Event, FeatureSnapshot, Fighter, RoundStats,
)
from features import FEATURE_VERSION
from snapshots.run import refresh_snapshots

if __package__:
    from .test_database import TemporaryDatabase
else:
    from test_database import TemporaryDatabase


def insert_history(connection):
    """Two bouts with one missing control measurement. Each fighter wins once."""
    first = Fighter(name="First", provisional_key="first", date_of_birth=date(1990, 1, 1))
    second = Fighter(name="Second", provisional_key="second")
    bouts = []
    with Session(connection, expire_on_commit=False) as session:
        for number, method in enumerate(["KO/TKO", "Submission"], start=1):
            event = Event(
                name=f"Event {number}", event_date=date(2024, 1, number),
                ufcstats_id=f"{number:016x}", event_url=f"event/{number}",
            )
            bout = Bout(
                event=event, weight_class="Lightweight", outcome_type="DECISIVE", method=method,
                time_format="3 Rnd (5-5-5)", ending_round=1, ending_time_seconds=60 * number,
                ufcstats_id=f"{number:016x}", fight_url=f"fight/{number}",
            )
            for index, fighter in enumerate([first, second], start=1):
                side = "A" if index == 1 else "B"
                result = "WIN" if index == number else "LOSS"
                participant = BoutFighter(fighter=fighter, side=side, result=result)
                landed = 4 if index == 1 else 2
                control = 10 if index == 1 else 5
                if number == 2 and index == 2:
                    control = None

                stats = RoundStats(
                    round_number=1, knockdowns=int(number == 1 and index == 1),
                    reversals=0, submission_attempts=int(number == 2 and index == 2),
                    control_seconds=control, takedowns_landed=1, takedowns_attempted=index,
                    body_landed=0, body_attempted=0, leg_landed=0, leg_attempted=0,
                    clinch_landed=0, clinch_attempted=0, ground_landed=0, ground_attempted=0,
                    sig_strikes_landed=landed, sig_strikes_attempted=6,
                    total_strikes_landed=landed, total_strikes_attempted=6,
                    head_landed=landed, head_attempted=6, distance_landed=landed, distance_attempted=6,
                )
                participant.rounds.append(stats)
                bout.participants.append(participant)

            session.add(bout)
            bouts.append(bout)
        session.commit()

    return first.id, second.id, [bout.id for bout in bouts]


def stored_rows(connection, version):
    query = select(FeatureSnapshot.__table__).where(FeatureSnapshot.feature_version == version)
    rows = connection.execute(query).mappings().all()
    return {(row.fighter_id, row.as_of_date): dict(row) for row in rows}


class SnapshotValidationTests(TemporaryDatabase):
    def test_expanded_history_matches_bouts_and_preserves_v1(self):
        with self.engine.begin() as connection:
            first, second, _ = insert_history(connection)
            refresh_snapshots(connection)
            baseline = stored_rows(connection, FEATURE_VERSION)
            refresh_expanded_snapshots(connection)
            expanded = stored_rows(connection, EXPANDED_VERSION)
            self.assertEqual(baseline, stored_rows(connection, FEATURE_VERSION))

        keys = {(fighter, date(2024, 1, day)) for fighter in (first, second) for day in (1, 2, 3)}
        self.assertEqual(set(expanded), keys)
        self.assertEqual(set(baseline), keys)
        for key in keys:
            for field in ("age_years", "prior_fights", "prior_win_rate", "last_fight_date",
                          "data_through", "days_since_last_fight", "prediction_eligible"):
                self.assertEqual(expanded[key][field], baseline[key][field], (key, field))

        debut = expanded[first, date(2024, 1, 1)]
        self.assertEqual(debut["elo_rating"], 1500)
        for field in ("avg_opponent_elo", "sig_strike_accuracy", "ko_win_rate", "avg_fight_seconds"):
            self.assertIsNone(debut[field])

        rematch = expanded[first, date(2024, 1, 2)]
        self.assertEqual(rematch["elo_rating"], 1516)
        self.assertEqual(rematch["win_streak"], 1)

        latest = date(2024, 1, 3)
        self.assertIsNone(expanded[second, latest]["age_squared_centered"])
        self.assertEqual(expanded[second, latest]["submission_win_rate"], 0.5)
        age = (latest - date(1990, 1, 1)).days / 365.2425
        expected = {
            "age_squared_centered": (age - 30) ** 2, "octagon_minutes": 3,
            "sig_strikes_landed_per_min": 8 / 3, "sig_strikes_absorbed_per_min": 4 / 3,
            "sig_strike_differential": 4 / 3, "sig_strike_accuracy": 8 / 12,
            "sig_strike_defense": 8 / 12, "knockdowns_per_15": 5, "knockdowns_suffered_per_15": 0,
            "sig_strikes_attempted_per_min": 4, "head_strike_accuracy": 8 / 12,
            "takedowns_per_15": 10, "takedown_attempts_per_15": 10,
            "takedown_accuracy": 1, "takedown_defense": 0.5,
            "control_fraction": 10 / 60, "control_differential": 5 / 60,
            "submission_attempts_per_15": 0, "reversals_per_15": 0,
            "last_3_win_rate": 0.5, "last_5_win_rate": 0.5,
            "last_3_sig_differential": 4 / 3, "last_3_takedown_defense": 0.5,
            "ko_win_rate": 0.5, "submission_win_rate": 0, "finish_rate": 0.5,
            "ko_loss_rate": 0, "submission_loss_rate": 0.5, "avg_fight_seconds": 90,
            "avg_opponent_elo": (1500 + 1484) / 2,
        }
        generated = {column.name for column in FeatureSnapshot.__table__.columns if column.computed is not None}
        self.assertEqual(set(expected), generated)
        for field, value in expected.items():
            self.assertAlmostEqual(expanded[first, latest][field], value, msg=field)
