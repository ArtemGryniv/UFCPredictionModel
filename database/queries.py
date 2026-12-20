"""Read the two inputs to the snapshot calculation, keyed by database ID."""
import pandas as pd
from sqlalchemy import select

from database.models import Bout, BoutFighter, Event, Fighter


def get_fighter_profiles(connection):
    query = select(
        Fighter.id.label("FIGHTER_KEY"),
        Fighter.date_of_birth.label("DOB"),
        Fighter.height_inches.label("HEIGHT_IN"),
        Fighter.reach_inches.label("REACH_IN"),
    ).where(Fighter.appearances.any())

    return pd.read_sql(query, connection, parse_dates=["DOB"])


def get_fighter_appearances(connection):
    query = (
        select(
            BoutFighter.fighter_id.label("FIGHTER_KEY"),
            Event.event_date.label("DATE"),
            BoutFighter.result.label("RESULT"),
        )
        .select_from(BoutFighter)
        .join(Bout)
        .join(Event)
    )
    appearances = pd.read_sql(query, connection, parse_dates=["DATE"])
    appearances["WIN"] = appearances["RESULT"].eq("WIN").astype(int)
    appearances["DECISIVE"] = appearances["RESULT"].isin(["WIN", "LOSS"]).astype(int)
    return appearances
