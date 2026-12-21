"""Decompose a fitted logistic prediction into signed contributions for fighter A."""
import pandas as pd


LABELS = {
    "age_years": "Age",
    "height_inches": "Height",
    "reach_inches": "Reach",
    "prior_fights": "Decisive UFC fights",
    "prior_win_rate": "UFC win rate",
    "days_since_last_fight": "Days since last fight",
    "age_squared_centered": "Squared age distance from 30",
    "octagon_minutes": "Time in the Octagon",
    "sig_strikes_landed_per_min": "Significant strikes landed per minute",
    "sig_strikes_absorbed_per_min": "Significant strikes absorbed per minute",
    "sig_strike_differential": "Significant strike differential",
    "sig_strike_accuracy": "Significant strike accuracy",
    "sig_strike_defense": "Significant strike defense",
    "knockdowns_per_15": "Knockdowns per 15 minutes",
    "knockdowns_suffered_per_15": "Knockdowns suffered per 15 minutes",
    "sig_strikes_attempted_per_min": "Significant strikes attempted per minute",
    "head_strike_accuracy": "Head strike accuracy",
    "takedowns_per_15": "Takedowns per 15 minutes",
    "takedown_attempts_per_15": "Takedown attempts per 15 minutes",
    "takedown_accuracy": "Takedown accuracy",
    "takedown_defense": "Takedown defense",
    "control_fraction": "Control time share",
    "control_differential": "Control time differential",
    "submission_attempts_per_15": "Submission attempts per 15 minutes",
    "reversals_per_15": "Reversals per 15 minutes",
    "last_3_win_rate": "Win rate over last 3 decisive fights",
    "last_5_win_rate": "Win rate over last 5 decisive fights",
    "win_streak": "Win streak",
    "loss_streak": "Loss streak",
    "last_3_sig_differential": "Last 3 fights’ strike differential",
    "last_3_takedown_defense": "Last 3 fights’ takedown defense",
    "fights_last_365_days": "Fights in the last year",
    "ko_win_rate": "Knockout win rate",
    "submission_win_rate": "Submission win rate",
    "finish_rate": "Finish rate",
    "ko_loss_rate": "Knockout loss rate",
    "submission_loss_rate": "Submission loss rate",
    "avg_fight_seconds": "Average fight length",
    "elo_rating": "Elo rating",
    "avg_opponent_elo": "Average opponent Elo",
    "adjusted_sig_strikes_landed_per_min": "Strikes landed above expectation",
    "adjusted_sig_strikes_absorbed_per_min": "Strikes avoided above expectation",
    "adjusted_sig_strike_accuracy": "Opponent-adjusted strike accuracy",
    "adjusted_sig_strike_defense": "Opponent-adjusted strike defense",
    "adjusted_knockdowns_per_15": "Opponent-adjusted knockdowns",
    "adjusted_takedown_accuracy": "Opponent-adjusted takedown accuracy",
    "adjusted_takedown_defense": "Opponent-adjusted takedown defense",
    "adjusted_control_fraction": "Opponent-adjusted control share",
}


def explain(model, features):
    """Return terms summing to the calibrated log odds, including imputed terms."""
    names = list(model.feature_names_in_)
    if set(names) != LABELS.keys() or features.keys() != LABELS.keys():
        raise ValueError("Expected the 48 expanded matchup differences.")
    if list(model.classes_) != [0, 1]:
        raise ValueError("Expected fighter A to be class 1.")

    row = pd.DataFrame([features], columns=names, dtype=float)
    missing = row.isna().to_numpy()[0]
    transformed = model[:-1].transform(row)[0]
    classifier = model["classifier"]
    terms = classifier.coef_[0] * transformed
    contributions = []
    for name, term, imputed in zip(names, terms, missing, strict=True):
        contributions.append({
            "feature": name,
            "label": LABELS[name],
            "log_odds": float(term),
            "imputed": bool(imputed),
        })
    contributions.sort(key=lambda item: abs(item["log_odds"]), reverse=True)
    return {"intercept": float(classifier.intercept_[0]), "contributions": contributions}
