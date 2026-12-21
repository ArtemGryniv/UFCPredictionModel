"""Feature groups and ablation candidates for walk-forward development folds."""
import math


GROUPS = {
    "Baseline": (
        "age_years", "height_inches", "reach_inches", "prior_fights",
        "prior_win_rate", "days_since_last_fight",
    ),
    "Age and experience": (
        "age_squared_centered", "octagon_minutes",
    ),
    "Striking": (
        "sig_strikes_landed_per_min", "sig_strikes_absorbed_per_min",
        "sig_strike_differential", "sig_strike_accuracy", "sig_strike_defense",
        "knockdowns_per_15", "knockdowns_suffered_per_15",
        "sig_strikes_attempted_per_min", "head_strike_accuracy",
    ),
    "Grappling": (
        "takedowns_per_15", "takedown_attempts_per_15", "takedown_accuracy",
        "takedown_defense", "control_fraction", "control_differential",
        "submission_attempts_per_15", "reversals_per_15",
    ),
    "Form": (
        "last_3_win_rate", "last_5_win_rate", "win_streak", "loss_streak",
        "last_3_sig_differential", "last_3_takedown_defense", "fights_last_365_days",
    ),
    "Finishing": (
        "ko_win_rate", "submission_win_rate", "finish_rate",
        "ko_loss_rate", "submission_loss_rate", "avg_fight_seconds",
    ),
    "Elo": (
        "elo_rating", "avg_opponent_elo",
    ),
}

BASE = GROUPS["Baseline"]
ALL = tuple(field for group in GROUPS.values() for field in group)


def ablations():
    """Yield additions to the baseline, then group and individual removals."""
    for name, fields in GROUPS.items():
        if name != "Baseline":
            yield f"Baseline + {name}", BASE + fields

    for name, fields in GROUPS.items():
        remaining = tuple(field for field in ALL if field not in fields)
        yield f"All - {name}", remaining

    for removed in ALL:
        remaining = tuple(field for field in ALL if field != removed)
        yield f"All - {removed}", remaining


def select_features(deltas):
    """Keep fields whose removal increased pooled development log loss."""
    if set(deltas) != set(ALL):
        raise ValueError("Expected one log-loss delta for each of the 40 candidate fields.")
    if not all(math.isfinite(value) for value in deltas.values()):
        raise ValueError("Log-loss deltas must be finite.")

    selected = tuple(field for field in ALL if deltas[field] > 0)
    return selected or BASE
