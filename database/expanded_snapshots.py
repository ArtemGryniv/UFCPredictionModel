"""Backfill v2 alongside v1 with python -m database.expanded_snapshots."""
from datetime import timedelta

from sqlalchemy import select, text

from database.connection import get_engine
from database.models import Bout, BoutFighter, Event, EXPANDED_VERSION, FeatureSnapshot
from snapshots.load import save_snapshots
from training.expanded_snapshots import build_expanded_snapshots


WRITABLE = {
    column.name for column in FeatureSnapshot.__table__.columns
    if column.computed is None and column.name != "created_at"
}


def expected_keys(connection):
    query = (
        select(BoutFighter.fighter_id, Event.event_date)
        .select_from(BoutFighter)
        .join(Bout)
        .join(Event)
        .distinct()
    )
    historical = set(connection.execute(query).tuples())
    if not historical:
        raise ValueError("No bouts available for expanded snapshots.")

    cutoff = max(day for _, day in historical) + timedelta(days=1)
    latest = {(fighter_id, cutoff) for fighter_id, _ in historical}
    return historical, latest, cutoff


def writable_records(frame):
    if not frame.columns.is_unique or set(frame.columns) != WRITABLE:
        raise ValueError("Expected exactly the writable expanded snapshot columns.")
    versions = frame["feature_version"]
    if versions.isna().any() or not versions.eq(EXPANDED_VERSION).all():
        raise ValueError("Only expanded snapshots can be written in this batch.")

    return frame.to_dict("records")


def refresh_expanded_snapshots(connection):
    """Write only the current v2 batch, retaining earlier cutoffs in the caller's transaction."""
    historical, latest, cutoff = expected_keys(connection)
    expected = historical | latest
    records = writable_records(build_expanded_snapshots(connection))
    keys = {(row["fighter_id"], row["as_of_date"]) for row in records}
    if keys != expected or len(records) != len(expected):
        raise ValueError("Expanded snapshot batch has missing, unexpected or duplicate keys.")

    counts = save_snapshots(connection, records, [])
    stored = select(FeatureSnapshot.fighter_id, FeatureSnapshot.as_of_date).where(
        FeatureSnapshot.feature_version == EXPANDED_VERSION
    )
    if not expected.issubset(connection.execute(stored).tuples()):
        raise ValueError("Incomplete expanded snapshot write.")

    return {
        "historical": len(historical),
        "latest": len(latest),
        "as_of": cutoff.isoformat(),
        **counts,
    }


def run_expanded_snapshots(engine):
    with engine.begin() as connection:
        # Use the weekly import lock so a backfill cannot publish stale history.
        if not connection.scalar(text("SELECT pg_try_advisory_xact_lock(67530809)")):
            raise RuntimeError("Another import or snapshot refresh is in progress")
        return refresh_expanded_snapshots(connection)


if __name__ == "__main__":
    print(run_expanded_snapshots(get_engine()))
