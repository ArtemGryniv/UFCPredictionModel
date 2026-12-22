"""Validate an upstream export before accepting it as a new data source."""
import csv
import re

from ingestion.github import FILES


HEADERS = {
    "ufc_event_details.csv": "EVENT,URL,DATE,LOCATION",
    "ufc_fighter_tott.csv": "FIGHTER,HEIGHT,WEIGHT,REACH,STANCE,DOB,URL",
    "ufc_fight_results.csv": "EVENT,BOUT,OUTCOME,WEIGHTCLASS,METHOD,ROUND,TIME,TIME FORMAT,REFEREE,DETAILS,URL",
    "ufc_fight_stats.csv": (
        "EVENT,BOUT,ROUND,FIGHTER,KD,SIG.STR.,SIG.STR. %,TOTAL STR.,TD,TD %,SUB.ATT,"
        "REV.,CTRL,HEAD,BODY,LEG,DISTANCE,CLINCH,GROUND"
    ),
}

URL_TYPES = {
    "ufc_event_details.csv": "event",
    "ufc_fighter_tott.csv": "fighter",
    "ufc_fight_results.csv": "fight",
}


def validate_export(directory):
    counts = {}
    for name in FILES:
        with (directory / name).open(encoding="utf-8-sig", newline="") as source:
            rows = csv.reader(source, strict=True)
            header = next(rows, None)
            if header != HEADERS[name].split(","):
                raise ValueError(f"Unexpected header in {name}")

            count = 0
            for row in rows:
                count += 1
                if len(row) != len(header) or not row[0].strip() or not row[1].strip():
                    raise ValueError(f"Incomplete record in {name} at line {rows.line_num}")
                if "URL" in header:
                    url = row[header.index("URL")]
                    kind = URL_TYPES[name]
                    if not re.fullmatch(rf"https?://ufcstats\.com/{kind}-details/[0-9a-f]{{16}}", url):
                        raise ValueError(f"Invalid URL in {name} at line {rows.line_num}")

            if not count:
                raise ValueError(f"No records in {name}")
            counts[name] = count

    return counts
