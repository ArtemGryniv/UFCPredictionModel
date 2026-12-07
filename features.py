"""Historical feature definitions shared by dataset preparation and serving."""


def build_daily_history(fighter_appearances):
    fighter_daily_history = (
        fighter_appearances
        .groupby(
            ["FIGHTER_KEY", "DATE"],
            as_index=False
        )
        .agg(
            DECISIVE_FIGHTS_TODAY=("DECISIVE", "sum"),
            WINS_TODAY=("WIN", "sum")
        )
        .sort_values(["FIGHTER_KEY", "DATE"])
        .reset_index(drop=True)
    )


    ### Calculate record BEFORE the current date ###

    fighter_daily_history["PRIOR_UFC_FIGHTS"] = (
        fighter_daily_history
        .groupby("FIGHTER_KEY")["DECISIVE_FIGHTS_TODAY"]
        .cumsum()
        - fighter_daily_history["DECISIVE_FIGHTS_TODAY"]
    )

    fighter_daily_history["PRIOR_UFC_WINS"] = (
        fighter_daily_history
        .groupby("FIGHTER_KEY")["WINS_TODAY"]
        .cumsum()
        - fighter_daily_history["WINS_TODAY"]
    )

    fighter_daily_history["PRIOR_UFC_LOSSES"] = (
        fighter_daily_history["PRIOR_UFC_FIGHTS"]
        - fighter_daily_history["PRIOR_UFC_WINS"]
    )

    fighter_daily_history["PRIOR_UFC_WIN_RATE"] = (
        fighter_daily_history["PRIOR_UFC_WINS"]
        / fighter_daily_history["PRIOR_UFC_FIGHTS"]
    ).where(
        fighter_daily_history["PRIOR_UFC_FIGHTS"] > 0
    )


    ### Days since previous UFC appearance ###

    fighter_daily_history["PREVIOUS_UFC_FIGHT_DATE"] = (
        fighter_daily_history
        .groupby("FIGHTER_KEY")["DATE"]
        .shift(1)
    )

    fighter_daily_history["DAYS_SINCE_LAST_FIGHT"] = (
        fighter_daily_history["DATE"]
        - fighter_daily_history["PREVIOUS_UFC_FIGHT_DATE"]
    ).dt.days
    return fighter_daily_history
