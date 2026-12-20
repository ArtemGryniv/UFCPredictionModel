"""One decisive bout per row, with features known before its event date."""
from datetime import date
import hashlib

import pandas as pd
from sqlalchemy import text

from features import FEATURE_VERSION
from model_config import FEATURE_COLUMNS


HOLDOUT_START = date(2026, 1, 1)
TRAINING_QUERY = text("""
    SELECT b.fight_url AS "URL", e.event_date AS "DATE",
           a.result AS "RESULT_A", z.result AS "RESULT_B",
           sa.data_through AS "THROUGH_A", sb.data_through AS "THROUGH_B",
           sa.age_years - sb.age_years AS "AGE_DIFF",
           sa.height_inches - sb.height_inches AS "HEIGHT_DIFF",
           sa.reach_inches - sb.reach_inches AS "REACH_DIFF",
           sa.prior_fights - sb.prior_fights AS "PRIOR_FIGHTS_DIFF",
           sa.prior_win_rate - sb.prior_win_rate AS "PRIOR_WIN_RATE_DIFF",
           sa.days_since_last_fight - sb.days_since_last_fight AS "DAYS_SINCE_LAST_FIGHT_DIFF"
    FROM bouts b
    JOIN events e ON e.id = b.event_id
    LEFT JOIN bout_fighters a ON a.bout_id = b.id AND a.side = 'A'
    LEFT JOIN bout_fighters z ON z.bout_id = b.id AND z.side = 'B'
    LEFT JOIN feature_snapshots sa ON sa.fighter_id = a.fighter_id
        AND sa.as_of_date = e.event_date AND sa.feature_version = :version
    LEFT JOIN feature_snapshots sb ON sb.fighter_id = z.fighter_id
        AND sb.as_of_date = e.event_date AND sb.feature_version = :version
    WHERE b.outcome_type = 'DECISIVE' AND e.event_date < :before
    ORDER BY e.event_date, b.fight_url
""")


def get_training_data(connection, *, before=HOLDOUT_START):
    data = pd.read_sql(
        TRAINING_QUERY, connection,
        params={"version": FEATURE_VERSION, "before": before},
        parse_dates=["DATE", "THROUGH_A", "THROUGH_B"],
    )
    if data.empty or not data["URL"].is_unique:
        raise ValueError("Expected one row per decisive fight. Check the historical import.")

    for side in ["A", "B"]:
        valid = data[f"THROUGH_{side}"] < data["DATE"]
        if not valid.all():
            raise ValueError(f"Missing or invalid pre-fight snapshots for side {side}. Run snapshots.run.")

    outcomes = data["RESULT_A"] + "/" + data["RESULT_B"]
    if not outcomes.isin(["WIN/LOSS", "LOSS/WIN"]).all():
        raise ValueError("A decisive fight must have one winner and one loser.")

    data["TARGET"] = data["RESULT_A"].eq("WIN").astype(int)
    return data[["URL", "DATE", "TARGET", *FEATURE_COLUMNS]].sort_values(
        ["DATE", "URL"]
    ).reset_index(drop=True)


def dataset_hash(data):
    serialized = data.to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\n")
    return hashlib.sha256(serialized.encode()).hexdigest()
