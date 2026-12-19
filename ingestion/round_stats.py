"""Convert one UFCStats row to the measurements for one fighter and round."""
import re


PAIRS = {
    "SIG.STR.": "sig_strikes",
    "TOTAL STR.": "total_strikes",
    "TD": "takedowns",
    "HEAD": "head",
    "BODY": "body",
    "LEG": "leg",
    "DISTANCE": "distance",
    "CLINCH": "clinch",
    "GROUND": "ground",
}


def seconds(value):
    if value in (None, "", "--"):
        return None

    match = re.fullmatch(r"(\d+):([0-5]\d)", value.strip())
    if not match:
        raise ValueError(f"Invalid clock {value!r}")

    return int(match[1]) * 60 + int(match[2])


def parse_pair(value):
    if value in ("", "--"):
        return None, None

    match = re.fullmatch(r"(\d+) of (\d+)", value.strip())
    if not match or int(match[1]) > int(match[2]):
        raise ValueError(f"Invalid landed/attempted count {value!r}")

    return int(match[1]), int(match[2])


def parse_round(row):
    number = re.fullmatch(r"Round ([1-9]\d*)", row["ROUND"].strip())
    if not number:
        raise ValueError("Missing or invalid round number")

    stats = {
        "round_number": int(number[1]),
        "control_seconds": seconds(row["CTRL"]),
    }
    for field, column in [("KD", "knockdowns"), ("SUB.ATT", "submission_attempts"), ("REV.", "reversals")]:
        value = row[field].strip()
        if value in ("", "--"):
            stats[column] = None
        elif re.fullmatch(r"\d+(?:\.0+)?", value):
            stats[column] = int(value.split(".")[0])
        else:
            raise ValueError(f"Invalid {field} count {value!r}")

    for field, column in PAIRS.items():
        landed, attempted = parse_pair(row[field])
        stats[column + "_landed"] = landed
        stats[column + "_attempted"] = attempted

    return stats
