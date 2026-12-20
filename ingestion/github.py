"""Fetch data only, pinned to a single revision of the public UFCStats export."""
import re
import subprocess
from pathlib import Path


REPOSITORY = "Greco1899/scrape_ufc_stats"
FILES = (
    "ufc_event_details.csv",
    "ufc_fighter_tott.csv",
    "ufc_fight_results.csv",
    "ufc_fight_stats.csv",
)


def fetch(url, *options):
    # macOS curl uses the system certificate store. Ignore personal .curlrc options.
    result = subprocess.run(
        ["curl", "--disable", "--fail", "--silent", "--show-error", "--retry", "2",
         "--connect-timeout", "15", "--max-time", "90", "--max-filesize", "50000000",
         *options, url],
        check=True, stdout=subprocess.PIPE, timeout=300,
    )
    
    return result.stdout


def latest_commit():
    url = f"https://api.github.com/repos/{REPOSITORY}/commits/HEAD"
    sha = fetch(url, "--header", "Accept: application/vnd.github.sha").decode("ascii").strip()
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("GitHub did not return a valid commit ID")
    
    return sha


def download(sha, directory: Path):
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Invalid commit ID")
    if any(directory.iterdir()):
        raise ValueError("Downloads require an empty staging directory")

    for name in FILES:
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{sha}/{name}"
        path = directory / name
        fetch(url, "--output", str(path))
        if not path.stat().st_size:
            raise ValueError(f"Empty download for {name}")
