"""Run the historical import with python -m ingestion.run."""
import hashlib

from sqlalchemy import func, insert, text, update

from database.connection import get_engine
from database.models import ImportErrorRecord, ImportRun
from ingestion.load import load_history
from model_config import PROJECT_ROOT


def import_history(connection, directory, errors, *, require_complete=False):
    counts = load_history(connection, directory, errors, require_complete=require_complete)
    connection.execute(text("SET CONSTRAINTS ALL IMMEDIATE"))
    if counts["rows_inserted"]:
        # Newly loaded tables can still have empty-table planner estimates.
        connection.execute(text("ANALYZE fighters, events, bouts, bout_fighters, round_stats"))

    return counts


def run_import(engine, directory=PROJECT_ROOT / "data"):
    hashes = {}
    for path in sorted(directory.glob("ufc_*.csv")):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

    with engine.begin() as connection:
        run_id = connection.scalar(
            insert(ImportRun).values(status="RUNNING", source_hashes=hashes).returning(ImportRun.id)
        )

    errors = []
    finish = update(ImportRun).where(ImportRun.id == run_id).values(finished_at=func.clock_timestamp())
    try:
        with engine.begin() as connection:
            # Serialize imports so the change counts use a consistent starting state.
            connection.execute(text("SELECT pg_advisory_xact_lock(67530809)"))
            counts = import_history(connection, directory, errors)
            counts["rows_rejected"] = len(errors)
            if errors:
                connection.execute(insert(ImportErrorRecord).values(import_run_id=run_id), errors)

            connection.execute(finish.values(status="COMPLETED", **counts))

    except Exception as error:
        with engine.begin() as connection:
            connection.execute(finish.values(status="FAILED"))
            connection.execute(insert(ImportErrorRecord).values(
                import_run_id=run_id,
                source_file="ingestion",
                error_message=str(error)[:2000],
            ))
        raise

    return {"run_id": run_id, **counts}


if __name__ == "__main__":
    print(run_import(get_engine()))
