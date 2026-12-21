"""Read development-only fighter histories and construct ordered matchup differences."""
import pandas as pd
from sqlalchemy import Date, bindparam, text

from database.models import EXPANDED_VERSION
from training.data import HOLDOUT_START
from training.performance import KEYS


FIGHTS = text("""
    SELECT b.fight_url AS "URL", e.event_date AS "DATE",
           a.fighter_id AS a_id, z.fighter_id AS b_id,
           a.result AS result_a, z.result AS result_b
    FROM bouts b
    JOIN events e ON e.id = b.event_id
    LEFT JOIN bout_fighters a ON a.bout_id = b.id AND a.side = 'A'
    LEFT JOIN bout_fighters z ON z.bout_id = b.id AND z.side = 'B'
    WHERE b.outcome_type = 'DECISIVE' AND e.event_date < :before
""").bindparams(bindparam("before", type_=Date))

# Match actual appearances, excluding archived publication cutoffs. Keep draws
# and no contests in the population used to fit smoothing priors.
HISTORY = text("""
    WITH fight_days AS (
        SELECT DISTINCT bf.fighter_id, e.event_date
        FROM bout_fighters bf
        JOIN bouts b ON b.id = bf.bout_id
        JOIN events e ON e.id = b.event_id
        WHERE e.event_date < :before
    )
    SELECT s.*
    FROM fight_days d
    LEFT JOIN feature_snapshots s ON s.fighter_id = d.fighter_id
        AND s.as_of_date = d.event_date AND s.feature_version = :version
    ORDER BY d.fighter_id, d.event_date
""").bindparams(bindparam("before", type_=Date))


def load_development(connection):
    """Return decisive fights and all pre-fight v2 snapshots before the holdout."""
    return load_sample(connection, before=HOLDOUT_START)


def load_sample(connection, *, before):
    """Load an explicitly bounded sample for the frozen model evaluation."""
    fights = pd.read_sql(FIGHTS, connection, params={"before": before}, parse_dates=["DATE"])
    if fights.empty or fights.isna().any().any() or not fights["URL"].is_unique:
        raise ValueError("Expected one complete row per decisive fight.")

    outcomes = fights["result_a"] + "/" + fights["result_b"]
    if not outcomes.isin(["WIN/LOSS", "LOSS/WIN"]).all() or fights["a_id"].eq(fights["b_id"]).any():
        raise ValueError("Each decisive fight needs distinct opponents and one winner.")

    fights["TARGET"] = fights["result_a"].eq("WIN").astype(int)
    fights = fights[["URL", "DATE", "TARGET", "a_id", "b_id"]]
    fights = fights.sort_values(["DATE", "URL"], ignore_index=True)

    history = pd.read_sql(
        HISTORY, connection, params={"before": before, "version": EXPANDED_VERSION},
        parse_dates=["as_of_date", "data_through", "last_fight_date"],
    )
    if history.empty or history[KEYS].isna().any().any() or history.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate v2 fighter-day snapshots. Run database.expanded_snapshots.")

    prior = history["data_through"] < history["as_of_date"]
    previous = history["last_fight_date"]
    if not prior.all() or (previous > history["data_through"]).any():
        raise ValueError("Only data from before the snapshot day is permitted.")
    return fights, history


def fighter_sides(fights, history, fields):
    """Match exact fighter-days. Preserve missing measurements for fold-local imputation."""
    fields = list(fields)
    columns = []
    for field in fields:
        smoothed = f"smoothed_{field}"
        columns.append(smoothed if smoothed in history else field)

    values = history[KEYS + columns].set_index(KEYS)
    if not values.index.is_unique:
        raise ValueError("Duplicate fighter-day snapshots.")
    matrix = values.to_numpy(dtype=float, na_value=float("nan"))
    sides = []
    for side in ("a_id", "b_id"):
        keys = pd.MultiIndex.from_arrays([fights[side], fights["DATE"]])
        positions = values.index.get_indexer(keys)
        if (positions < 0).any():
            raise ValueError(f"Missing exact fighter-day snapshot for {side}.")
        sides.append(pd.DataFrame(matrix[positions], index=fights.index, columns=fields))

    return sides[0], sides[1]


def differences(fights, history, fields):
    first, second = fighter_sides(fights, history, fields)
    return first - second
