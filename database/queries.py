"""Read fighter history and serving snapshots from PostgreSQL."""
import pandas as pd
from sqlalchemy import and_, func, select

from database.models import Bout, BoutFighter, Event, FeatureSnapshot, Fighter, ImportRun, RoundStats


def get_fighter_profiles(connection):
    query = select(
        Fighter.id.label("FIGHTER_KEY"),
        Fighter.date_of_birth.label("DOB"),
        Fighter.height_inches.label("HEIGHT_IN"),
        Fighter.reach_inches.label("REACH_IN"),
    ).where(Fighter.appearances.any())

    return pd.read_sql(query, connection, parse_dates=["DOB"])


def get_fighter_appearances(connection):
    query = (
        select(
            BoutFighter.fighter_id.label("FIGHTER_KEY"),
            Event.event_date.label("DATE"),
            BoutFighter.result.label("RESULT"),
        )
        .select_from(BoutFighter)
        .join(Bout)
        .join(Event)
    )
    appearances = pd.read_sql(query, connection, parse_dates=["DATE"])
    appearances["WIN"] = appearances["RESULT"].eq("WIN").astype(int)
    appearances["DECISIVE"] = appearances["RESULT"].isin(["WIN", "LOSS"]).astype(int)
    return appearances


def published_revision():
    # Only the automated job commits history and snapshots together.
    return select(func.max(ImportRun.id)).where(
        ImportRun.status == "COMPLETED",
        ImportRun.source_hashes["github_commit"].as_string().is_not(None),
    )


def get_latest_snapshots(connection, feature_version):
    # The batch date is one day after the last recorded bout. A per-fighter
    # maximum could silently mix historical rows with a partial refresh.
    last_event = (
        select(func.max(Event.event_date))
        .select_from(Event)
        .join(Bout)
        .scalar_subquery()
    )
    query = (
        select(
            Fighter.ufcstats_id, Fighter.name, Fighter.profile_url,
            FeatureSnapshot.as_of_date, FeatureSnapshot.data_through,
            FeatureSnapshot.age_years, FeatureSnapshot.height_inches, FeatureSnapshot.reach_inches,
            FeatureSnapshot.prior_fights, FeatureSnapshot.prior_wins, FeatureSnapshot.prior_losses,
            FeatureSnapshot.prior_win_rate, FeatureSnapshot.last_fight_date,
            FeatureSnapshot.days_since_last_fight, FeatureSnapshot.prediction_eligible,
            FeatureSnapshot.data_quality_flags,
            published_revision().scalar_subquery().label("revision"),
        )
        .select_from(Fighter)
        .outerjoin(FeatureSnapshot, and_(
            FeatureSnapshot.fighter_id == Fighter.id,
            FeatureSnapshot.feature_version == feature_version,
            FeatureSnapshot.as_of_date == last_event + 1,
        ))
        .where(Fighter.appearances.any())
        .order_by(Fighter.ufcstats_id)
    )
    return connection.execute(query).mappings().all()


def get_bout_rounds(connection, *, before=None):
    """Yield consecutive rows per bout, including participants without recorded rounds."""
    measurements = [column for column in RoundStats.__table__.columns if not column.primary_key]
    query = (
        select(
            Bout.id.label("bout_id"), Bout.ufcstats_id.label("fight_id"),
            Bout.event_id, Event.event_date, Bout.weight_class, Bout.outcome_type,
            Bout.method, Bout.time_format, Bout.ending_round, Bout.ending_time_seconds,
            BoutFighter.fighter_id, BoutFighter.side, BoutFighter.result,
            RoundStats.round_number, *measurements,
        )
        .select_from(Bout)
        .join(Event, Event.id == Bout.event_id)
        .join(BoutFighter, BoutFighter.bout_id == Bout.id)
        .outerjoin(RoundStats, and_(
            RoundStats.bout_id == BoutFighter.bout_id,
            RoundStats.fighter_id == BoutFighter.fighter_id,
        ))
        .order_by(Event.event_date, Bout.id, BoutFighter.side, RoundStats.round_number)
    )
    if before is not None:
        query = query.where(Event.event_date < before)
    with connection.execute(query.execution_options(yield_per=1000)) as result:
        yield from result.mappings()
