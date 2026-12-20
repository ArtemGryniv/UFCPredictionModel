"""Refresh PostgreSQL snapshots with python -m snapshots.run."""
from sqlalchemy import text

from database.connection import get_engine
from database.queries import get_fighter_appearances, get_fighter_profiles
from snapshots.generate import generate_snapshots
from snapshots.load import save_snapshots


def run_snapshots(engine):
    with engine.begin() as connection:
        # Share the import lock so both queries see the same completed import.
        connection.execute(text("SELECT pg_advisory_xact_lock(67530809)"))
        return refresh_snapshots(connection)


def refresh_snapshots(connection):
    profiles = get_fighter_profiles(connection)
    appearances = get_fighter_appearances(connection)
    historical, latest = generate_snapshots(profiles, appearances)
    counts = save_snapshots(connection, historical, latest)

    return {
        "historical": len(historical),
        "latest": len(latest),
        "as_of": latest[0]["as_of_date"].isoformat(),
        **counts,
    }


if __name__ == "__main__":
    print(run_snapshots(get_engine()))
