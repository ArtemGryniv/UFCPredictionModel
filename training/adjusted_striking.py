"""Pair significant strikes and knockdowns with the opponent's pre-bout rates."""

# Each tuple gives the bout count and exposure, opponent count and exposure,
# unit conversion, direction and smoothing unit. Positive residuals favor the fighter.
STRIKING = {
    "sig_strikes_landed_per_min": (
        "sig_strikes_landed", "stats_seconds",
        "sig_strikes_absorbed", "stats_seconds",
        60, 1, "seconds",
    ),
    "sig_strikes_absorbed_per_min": (
        "sig_strikes_absorbed", "stats_seconds",
        "sig_strikes_landed", "stats_seconds",
        60, -1, "seconds",
    ),
    "sig_strike_accuracy": (
        "sig_strikes_landed", "sig_strikes_attempted",
        "sig_strikes_absorbed", "sig_strikes_faced",
        1, 1, "strike_attempts",
    ),
    "sig_strike_defense": (
        "sig_strikes_absorbed", "sig_strikes_faced",
        "sig_strikes_landed", "sig_strikes_attempted",
        1, -1, "strike_attempts",
    ),
    "knockdowns_per_15": (
        "knockdowns", "stats_seconds",
        "knockdowns_suffered", "stats_seconds",
        900, 1, "seconds",
    ),
}
