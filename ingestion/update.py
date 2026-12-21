"""Check GitHub and publish one complete, validated UFC dataset transactionally."""
import argparse
import hashlib
import tempfile
from pathlib import Path

from sqlalchemy import func, insert, select, text, update

from database.catalog import build_catalog_from_db
from database.connection import get_engine
from database.expanded_snapshots import refresh_expanded_snapshots
from database.models import ImportErrorRecord, ImportRun
from ingestion.github import FILES, download, latest_commit
from ingestion.run import import_history
from ingestion.validate import validate_export
from snapshots.run import refresh_snapshots


def incomplete_bouts(connection):
    # Some early bouts have no published rounds. Don't allow new gaps.
    query = text("""
        SELECT b.id
        FROM bouts b LEFT JOIN round_stats r ON r.bout_id = b.id
        GROUP BY b.id
        HAVING count(r.round_number) <> 2 * b.ending_round
    """)
    return set(connection.scalars(query))


def publish(connection, directory):
    existing_gaps = incomplete_bouts(connection)
    errors = []
    counts = import_history(connection, directory, errors, require_complete=True)
    if incomplete_bouts(connection) - existing_gaps:
        raise ValueError("Missing round statistics for one or more bouts")

    for error in errors:
        if not error["error_message"].startswith((
            "Missing profile for ", "Bout excluded for missing fighter profile",
            "Ambiguous matchup", "Missing or invalid round number",
        )):
            raise ValueError(f"Unexpected data rejection: {error['error_message']}")

    snapshots = refresh_snapshots(connection)
    expanded = refresh_expanded_snapshots(connection)
    for field in ("historical", "latest", "as_of"):
        if expanded[field] != snapshots[field]:
            raise ValueError(f"Snapshot versions disagree on {field}")

    catalog = build_catalog_from_db(connection)
    if len(catalog["fighters"]) != snapshots["latest"]:
        raise ValueError("Snapshot batch is incomplete")

    counts["rows_rejected"] = len(errors)
    return counts, errors, snapshots, expanded


def update_from_github(engine, *, force=False):
    hashes = {}
    try:
        with engine.begin() as connection:
            # Serialize with manual ingestion and snapshot generation, including the SHA check.
            if not connection.scalar(text("SELECT pg_try_advisory_xact_lock(67530809)")):
                raise RuntimeError("Another import or snapshot refresh is in progress")

            previous = connection.scalar(
                select(ImportRun.source_hashes)
                .where(ImportRun.status == "COMPLETED")
                .order_by(ImportRun.finished_at.desc(), ImportRun.id.desc())
                .limit(1)
            )
            if not previous:
                raise ValueError("Import the original historical CSVs before enabling updates")

            sha = latest_commit()
            hashes["github_commit"] = sha
            if previous.get("github_commit") == sha and not force:
                return {"status": "unchanged", "commit": sha}

            with tempfile.TemporaryDirectory(prefix="ufc-update-") as tmp:
                directory = Path(tmp)
                download(sha, directory)
                validate_export(directory)
                for name in FILES:
                    hashes[name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()

                run_id = connection.scalar(
                    insert(ImportRun).values(status="RUNNING", source_hashes=hashes).returning(ImportRun.id)
                )
                counts, errors, snapshots, expanded = publish(connection, directory)

            if errors:
                connection.execute(insert(ImportErrorRecord).values(import_run_id=run_id), errors)
            connection.execute(
                update(ImportRun).where(ImportRun.id == run_id)
                .values(status="COMPLETED", finished_at=func.clock_timestamp(), **counts)
            )

        return {
            "status": "updated", "commit": sha, "run_id": run_id, **counts,
            "snapshots": snapshots, "expanded_snapshots": expanded,
        }

    except Exception as error:
        # Record the failure separately, after rollback. A failed SHA is never a checkpoint.
        with engine.begin() as connection:
            failed = connection.scalar(insert(ImportRun).values(
                status="FAILED", source_hashes=hashes, finished_at=func.clock_timestamp(),
            ).returning(ImportRun.id))
            connection.execute(insert(ImportErrorRecord).values(
                import_run_id=failed, source_file="github", error_message=str(error)[:2000],
            ))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Reprocess even if the GitHub commit is unchanged")
    args = parser.parse_args()
    print(update_from_github(get_engine(), force=args.force))
