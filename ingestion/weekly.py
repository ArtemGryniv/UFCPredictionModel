"""Entry point for the Saturday macOS LaunchAgent."""
import subprocess
from datetime import datetime

from database.connection import get_engine
from ingestion.update import update_from_github


def main():
    print(datetime.now().astimezone().isoformat(), "Starting weekly UFC update", flush=True)
    subprocess.run(
        ["docker", "compose", "up", "-d", "--wait", "db"],
        check=True, timeout=180,
    )
    print(update_from_github(get_engine()), flush=True)


if __name__ == "__main__":
    main()
