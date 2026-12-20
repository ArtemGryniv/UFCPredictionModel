"""Shared PostgreSQL batch writes for history and snapshots."""
from itertools import chain
from operator import itemgetter

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert


def sync(connection, model, rows, counts, *, require_complete=False):
    """Compare by source ID or composite key. Never delete absent records."""
    table = model.__table__
    keys = ["ufcstats_id"] if "ufcstats_id" in table.c else list(table.primary_key.columns.keys())
    identity = itemgetter(*keys)
    # Read only fields supplied by this writer. In particular, v1 snapshot
    # generation needs neither expanded inputs nor generated columns.
    rows = iter(rows)
    first = next(rows, None)
    columns = list(first) if first is not None else keys
    current = {}
    query = select(*(table.c[name] for name in columns))
    for stored in connection.execute(query).mappings():
        current[identity(stored)] = stored

    seen = {}
    batch = []
    for row in chain([first] if first is not None else [], rows):
        if row.keys() != first.keys():
            raise ValueError(f"Inconsistent fields in {table.name} batch")
        key = identity(row)
        if key in seen:
            if seen[key] != row:
                raise ValueError(f"Conflicting {table.name} key {key}")
            continue
        seen[key] = row

        previous = current.get(key)
        if previous is None:
            counts["rows_inserted"] += 1
        elif any(previous[field] != value for field, value in row.items()):
            counts["rows_updated"] += 1
        else:
            continue

        batch.append(row)
        if len(batch) == 500:
            upsert(connection, table, keys, batch)
            batch = []

    if require_complete and not current.keys() <= seen.keys():
        raise ValueError(f"Export would omit existing {table.name} records")

    if batch:
        upsert(connection, table, keys, batch)


def upsert(connection, table, keys, batch):
    statement = insert(table)
    changes = {}
    for column in batch[0]:
        if column not in keys:
            changes[column] = statement.excluded[column]

    if "updated_at" in table.c:
        changes["updated_at"] = func.now()

    connection.execute(statement.on_conflict_do_update(index_elements=keys, set_=changes), batch)
