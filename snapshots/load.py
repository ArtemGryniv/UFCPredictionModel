"""Persist both sets of snapshots using the caller's transaction."""
from itertools import chain

from database.models import FeatureSnapshot
from database.sync import sync


def save_snapshots(connection, historical, latest):
    counts = {"rows_inserted": 0, "rows_updated": 0}
    sync(connection, FeatureSnapshot, chain(historical, latest), counts)
    return counts
