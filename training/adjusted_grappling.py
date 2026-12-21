"""Compare grappling outcomes with the opponent's pre-bout rates."""

# Bout count and exposure, opponent count and exposure, scale, sign, smoothing unit.
GRAPPLING = {
    "takedown_accuracy": (
        "takedowns_landed", "takedowns_attempted",
        "takedowns_conceded", "takedowns_faced",
        1, 1, "takedown_attempts",
    ),
    # Conceding fewer takedowns than the opponent typically lands is positive.
    "takedown_defense": (
        "takedowns_conceded", "takedowns_faced",
        "takedowns_landed", "takedowns_attempted",
        1, -1, "takedown_attempts",
    ),
    "control_fraction": (
        "control_seconds", "control_measured_seconds",
        "opponent_control_seconds", "control_measured_seconds",
        1, 1, "seconds",
    ),
}
