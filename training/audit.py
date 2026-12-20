"""Read-only audit of UFC history for feature engineering. Run python -m training.audit."""
from collections import Counter, defaultdict
import json
import re

from sqlalchemy import text

from database.connection import get_engine
from database.models import RoundStats
from model_config import PROJECT_ROOT
from training.data import HOLDOUT_START


OUTPUT = PROJECT_ROOT / "artifacts" / "phase6-audit"
MEASURES = [column.name for column in RoundStats.__table__.columns if not column.primary_key]
PAIRS = [field.removesuffix("_landed") for field in MEASURES if field.endswith("_landed")]


def elapsed_rounds(time_format, ending_round, final_seconds):
    """Return actual seconds fought in each round, including partial overtime."""
    if not ending_round or ending_round < 1 or final_seconds is None or final_seconds < 0:
        return None
    if time_format == "No Time Limit":
        return [final_seconds] if ending_round == 1 else None

    match = re.fullmatch(r"(\d+) Rnd(?: \+ (\d*)OT)? \((\d+(?:-\d+)*)\)", time_format or "")
    if not match:
        return None

    overtime = 0 if match[2] is None else int(match[2] or 1)
    lengths = [int(value) * 60 for value in match[3].split("-")]
    if len(lengths) != int(match[1]) + overtime or min(lengths) <= 0:
        return None
    if ending_round > len(lengths) or final_seconds > lengths[ending_round - 1]:
        return None
    return lengths[:ending_round - 1] + [final_seconds]


def measurement_errors(row):
    errors = []
    for field in MEASURES:
        if row[field] is not None and row[field] < 0:
            errors.append("negative_" + field)

    for prefix in PAIRS:
        landed = row[prefix + "_landed"]
        attempted = row[prefix + "_attempted"]
        if landed is not None and attempted is not None and landed > attempted:
            errors.append(prefix + "_over_attempts")

    for suffix in ("_landed", "_attempted"):
        significant = row["sig_strikes" + suffix]
        total = row["total_strikes" + suffix]
        if significant is None:
            continue
        if total is not None and significant > total:
            errors.append("significant_over_total" + suffix)
        for label, parts in [("target", ("head", "body", "leg")), ("position", ("distance", "clinch", "ground"))]:
            values = [row[part + suffix] for part in parts]
            if None not in values and sum(values) != significant:
                errors.append(label + "_sum_mismatch" + suffix)
    return errors


def method_group(method):
    if method in ("Decision - Unanimous", "Decision - Majority", "Decision - Split"):
        return "decision"
    return {
        "KO/TKO": "ko_tko",
        "TKO - Doctor's Stoppage": "doctor_stoppage",
        "Submission": "submission",
        "DQ": "disqualification",
    }.get(method, "other")


def history_coverage(bouts):
    """Count history strictly before each date. Only score decisive target bouts."""
    total = Counter()
    decisive = Counter()
    coverage = Counter()
    for day in sorted(bouts):
        today = Counter()
        for fighters, outcome in bouts[day]:
            today.update(fighters)
            if outcome != "DECISIVE":
                continue
            coverage["decisive_bouts"] += 1
            debutants = sum(total[f] == 0 for f in fighters)
            coverage["any_debut"] += int(debutants > 0)
            coverage["both_debut"] += int(debutants == 2)
            coverage["debut_appearances"] += debutants

            for minimum in (1, 3, 5):
                ready = sum(decisive[f] >= minimum for f in fighters)
                coverage[f"both_prior_{minimum}"] += int(ready == 2)
                coverage[f"appearances_prior_{minimum}"] += ready

        coverage["multi_bout_fighter_days"] += sum(n > 1 for n in today.values())
        total.update(today)
        for fighters, outcome in bouts[day]:
            if outcome == "DECISIVE":
                decisive.update(fighters)

    coverage["fighters"] = len(total)
    for minimum in (1, 3, 5):
        coverage[f"fighters_with_{minimum}"] = sum(decisive[f] >= minimum for f in total)
    return dict(coverage)


def audit(connection):
    bouts = connection.execute(text("""
        SELECT b.id, b.ufcstats_id, e.event_date, b.outcome_type, b.method,
               b.time_format, b.ending_round, b.ending_time_seconds,
               array_agg(f.fighter_id ORDER BY f.side) AS fighters
        FROM bouts b JOIN events e ON e.id = b.event_id
        JOIN bout_fighters f ON f.bout_id = b.id
        GROUP BY b.id, e.event_date
        ORDER BY e.event_date, b.ufcstats_id
    """)).mappings().all()
    if not bouts:
        raise ValueError("Import UFC history before running the audit.")

    rounds = defaultdict(list)
    for row in connection.execute(RoundStats.__table__.select()).mappings():
        rounds[row["bout_id"]].append(row)

    years = defaultdict(Counter)
    methods = defaultdict(Counter)
    formats = Counter()
    missing = Counter()
    history = defaultdict(list)
    issues = defaultdict(list)
    counts = Counter()
    no_stats = []
    for bout in bouts:
        day = bout["event_date"]
        year = years[day.year]
        fid = bout["ufcstats_id"]
        outcome = bout["outcome_type"]
        history[day].append((bout["fighters"], outcome))
        methods[outcome][bout["method"] or "missing"] += 1
        formats[bout["time_format"] or "missing"] += 1
        rows = rounds[bout["id"]]
        number = bout["ending_round"]
        durations = elapsed_rounds(bout["time_format"], number, bout["ending_time_seconds"])
        if durations is None or sum(durations) == 0:
            issues["unusable_duration"].append(fid)
        else:
            counts["duration_known"] += 1

        expected = {(f, n) for f in bout["fighters"] for n in range(1, (number or 0) + 1)}
        actual = {(r["fighter_id"], r["round_number"]) for r in rows}
        complete = bool(expected) and actual == expected and len(rows) == len(expected)
        year["bouts"] += 1
        year["expected_rows"] += len(expected)
        year["rows"] += len(rows)
        year["complete"] += int(complete)
        if not rows:
            no_stats.append({"id": fid, "date": day.isoformat()})
        elif not complete:
            issues["partial_or_unexpected_rounds"].append(fid)

        controls = defaultdict(list)
        absent = Counter()
        for row in rows:
            n = row["round_number"]
            identifier = f"{fid}/round-{n}/fighter-{row['fighter_id']}"
            for field in MEASURES:
                if row[field] is None:
                    absent[field] += 1
            for error in measurement_errors(row):
                issues[error].append(identifier)
            for prefix in ("sig_strikes", "takedowns"):
                if row[prefix + "_attempted"] == 0:
                    counts[prefix + "_zero_attempt_rows"] += 1
            control = row["control_seconds"]
            if control is not None and durations and 1 <= n <= len(durations):
                controls[n].append(control)
                if control > durations[n - 1]:
                    issues["individual_control_over_round"].append(identifier)

        for n, values in controls.items():
            if len(values) == 2 and sum(values) > durations[n - 1]:
                excess = sum(values) - durations[n - 1]
                issues["combined_control_over_round"].append(f"{fid}/round-{n}/excess-{excess}s")
        missing.update(absent)
        year["missing_control"] += absent["control_seconds"]
        year["all_values_present"] += int(complete and not absent)
        if absent:
            year.update({"missing_" + k: v for k, v in absent.items() if k != "control_seconds"})

    totals = Counter()
    for year in years.values():
        totals.update(year)
    totals.update(counts)
    totals["no_round_stats"] = len(no_stats)
    return {
        "start": min(history).isoformat(), "end": max(history).isoformat(),
        "totals": dict(totals), "years": dict(years), "formats": dict(formats),
        "methods": {key: dict(values) for key, values in methods.items()},
        "decisive_method_groups": dict(group_methods(methods["DECISIVE"])),
        "missing_by_field": {field: missing[field] for field in MEASURES},
        "issues": {key: sorted(values) for key, values in issues.items()},
        "no_round_stats": no_stats,
        "all_history": history_coverage(history),
        "development_coverage": prior_coverage(connection),
        "development_before": HOLDOUT_START.isoformat(),
        "development_history": history_coverage({d: rows for d, rows in history.items() if d < HOLDOUT_START}),
    }


def group_methods(methods):
    result = Counter()
    for method, count in methods.items():
        result[method_group(method)] += count
    return result


def prior_coverage(connection):
    """Count usable denominators without using any round from the current date."""
    query = text("""
        WITH appearances AS (
            SELECT b.id, bf.fighter_id, e.event_date, b.outcome_type,
                   f.date_of_birth, sum(r.takedowns_attempted) AS td,
                   sum(r.sig_strikes_attempted) AS strikes,
                   sum(r.control_seconds) AS control
            FROM bouts b
            JOIN events e ON e.id = b.event_id
            JOIN bout_fighters bf ON bf.bout_id = b.id
            JOIN fighters f ON f.id = bf.fighter_id
            LEFT JOIN round_stats r ON r.bout_id = b.id AND r.fighter_id = bf.fighter_id
            WHERE e.event_date < :before
            GROUP BY b.id, bf.fighter_id, e.event_date, f.date_of_birth
        ), history AS (
            SELECT a.*,
                   sum(a.td) OVER prior AS own_td,
                   sum(o.td) OVER prior AS faced_td,
                   sum(a.strikes) OVER prior AS own_strikes,
                   sum(o.strikes) OVER prior AS faced_strikes,
                   count(a.control) OVER prior AS measured_control,
                   count(*) OVER prior AS previous
            FROM appearances a JOIN appearances o ON o.id = a.id AND o.fighter_id <> a.fighter_id
            WINDOW prior AS (PARTITION BY a.fighter_id ORDER BY a.event_date
                             GROUPS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        )
        SELECT id, bool_and(date_of_birth IS NOT NULL AND date_of_birth < event_date) AS known_age,
               bool_and(coalesce(own_td, 0) > 0) AS takedown_accuracy,
               bool_and(coalesce(faced_td, 0) > 0) AS takedown_defense,
               bool_and(coalesce(own_strikes, 0) > 0) AS striking_accuracy,
               bool_and(coalesce(faced_strikes, 0) > 0) AS striking_defense,
               bool_and(measured_control > 0) AS any_control_history,
               bool_and(previous > 0 AND measured_control = previous) AS full_control_history,
               bool_and(previous > 0) AS both_experienced
        FROM history WHERE outcome_type = 'DECISIVE' GROUP BY id
    """)
    result = Counter()
    for row in connection.execute(query, {"before": HOLDOUT_START}).mappings():
        for field in row:
            if field != "id":
                result[field] += int(row[field])
    return dict(result)


def markdown(report):
    totals = report["totals"]
    lines = [
        "# UFC feature data audit", "",
        f"Recorded bouts from {report['start']} through {report['end']}. "
        "Coverage refers to imported data. Excluded source bouts can make a fighter appear to debut later.",
        "", "## Round and duration coverage", "",
        f"- {totals['complete']:,} of {totals['bouts']:,} bouts have both fighters in every recorded round.",
        f"- {totals['rows']:,} of {totals['expected_rows']:,} expected fighter-round rows are present.",
        f"- {totals['all_values_present']:,} bouts have all measurements. Missing control is unknown, not zero.",
        f"- {totals['duration_known']:,} elapsed times are calculable from the round schedule and final clock. "
        "Time between rounds is excluded. This checks internal consistency, not the official record.",
        "", "| Year | Bouts | Complete rounds | Fighter-round rows | Missing control values |",
        "|---|---:|---:|---:|---:|",
    ]
    for year, row in sorted(report["years"].items()):
        lines.append(f"| {year} | {row['bouts']} | {row['complete']} | {row['rows']} | {row['missing_control']} |")

    lines.extend(["", "## Missing measurements and consistency", ""])
    for field, count in report["missing_by_field"].items():
        if count:
            lines.append(f"- {field} missing in {count} recorded rows.")
    lines.append(f"- Zero takedown attempts in {totals['takedowns_zero_attempt_rows']:,} rows "
                 f"and zero significant strike attempts in {totals['sig_strikes_zero_attempt_rows']:,}.")
    lines.append("- Checks cover negative counts, landed versus attempted, significant versus total, "
                 "strike breakdowns, elapsed time and individual and combined control.")
    if not report["issues"]:
        lines.append("- No inconsistencies detected in the recorded values.")
    for key, items in report["issues"].items():
        lines.append(f"- {key} flagged {len(items)} times. See audit.json for identifiers.")

    lines.extend(["", "## Experience before a bout", "",
                  "Debut means no earlier recorded appearance. History counts exclude all same-day outcomes. "
                  "Wins and losses count toward form. Draws and no-contests count toward experience.",
                  "", "| Scope | Decisive fights | Any debut | Both debut | Both with 3+ prior decisive | Both with 5+ prior decisive |",
                  "|---|---:|---:|---:|---:|---:|"])
    for key, label in [("all_history", "All dates"), ("development_history", "Development")]:
        row = report[key]
        lines.append(f"| {label} | {row['decisive_bouts']} | {row['any_debut']} | {row['both_debut']} | "
                     f"{row['both_prior_3']} | {row['both_prior_5']} |")
    lines.extend(["", "Decisive results include disqualifications.", ""])
    history = report["all_history"]
    lines.append(f"At dataset end, {history['fighters_with_3']:,} of {history['fighters']:,} fighters "
                 f"have at least three decisive results and {history['fighters_with_5']:,} have five or more.")
    lines.extend(["", "## Development coverage for both fighters", "",
                  f"Decisive bouts before {report['development_before']}. Accuracy and defense require "
                  "at least one recorded attempt across earlier bouts. This is a minimum, not a reliability threshold.",
                  "", "| Available inputs | Bouts | Share |", "|---|---:|---:|"])
    total = report["development_history"]["decisive_bouts"]
    for key, value in report["development_coverage"].items():
        lines.append(f"| {key.replace('_', ' ')} | {value:,} | {value / total:.1%} |")

    lines.extend(["", "## Recorded methods by outcome", "", "| Outcome | Method | Bouts |", "|---|---|---:|"])
    for outcome, methods in report["methods"].items():
        for method, count in sorted(methods.items()):
            lines.append(f"| {outcome} | {method} | {count} |")

    lines.extend(["", "## Recommendations for feature design", "",
                  "- Retain short histories and track the sample size. Test smoothing within training folds.",
                  "- Aggregate counts before dividing. Distinguish zero attempts from unavailable measurements.",
                  "- Use only measured rounds for control-time denominators. Include partial final rounds.",
                  "- Keep doctor stoppages and disqualifications separate until a finish policy is chosen.",
                  "- For streaks and Elo, calculate pre-day values before updating any same-day results.",
                  "", "The accompanying audit.json lists time formats, field counts and affected bout IDs."])
    return "\n".join(lines) + "\n"


def main():
    engine = get_engine()
    with engine.begin() as connection:
        connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        report = audit(connection)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (OUTPUT / "audit.md").write_text(markdown(report))
    print(report["totals"])
    print({key: len(values) for key, values in report["issues"].items()})
    print("Saved report in", OUTPUT)


if __name__ == "__main__":
    main()
