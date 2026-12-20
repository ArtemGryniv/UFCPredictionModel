"""Add the optional phase6-expanded-v2 inputs and stored raw measurements."""
from alembic import op
import sqlalchemy as sa


revision = "6f3b20ea915d"
down_revision = "dc9381883b31"
branch_labels = None
depends_on = None


# Keep this revision independent of future changes to the Python models.
COUNTS = (
    "prior_appearances",
    "fight_seconds",
    "stats_seconds",
    "sig_strikes_landed",
    "sig_strikes_attempted",
    "sig_strikes_absorbed",
    "sig_strikes_faced",
    "head_landed",
    "head_attempted",
    "knockdowns",
    "knockdowns_suffered",
    "takedowns_landed",
    "takedowns_attempted",
    "takedowns_conceded",
    "takedowns_faced",
    "control_seconds",
    "opponent_control_seconds",
    "control_measured_seconds",
    "submission_attempts",
    "reversals",
    "last_3_wins",
    "last_5_wins",
    "win_streak",
    "loss_streak",
    "last_3_stats_seconds",
    "last_3_sig_landed",
    "last_3_sig_absorbed",
    "last_3_takedowns_faced",
    "last_3_takedowns_conceded",
    "fights_last_365_days",
    "ko_wins",
    "submission_wins",
    "ko_losses",
    "submission_losses",
    "doctor_stoppage_wins",
    "doctor_stoppage_losses",
    "rated_opponents",
)
RATINGS = ("elo_rating", "opponent_elo_sum")

GENERATED = {
    "age_squared_centered": (
        "(age_years - 30) * (age_years - 30)"
    ),
    "octagon_minutes": (
        "fight_seconds / 60.0"
    ),
    "sig_strikes_landed_per_min": (
        "(60.0 * (sig_strikes_landed))::double precision / NULLIF(stats_seconds, 0)"
    ),
    "sig_strikes_absorbed_per_min": (
        "(60.0 * (sig_strikes_absorbed))::double precision / NULLIF(stats_seconds, 0)"
    ),
    "sig_strike_differential": (
        "(60.0 * (sig_strikes_landed - sig_strikes_absorbed))::double precision / "
        "NULLIF(stats_seconds, 0)"
    ),
    "sig_strike_accuracy": (
        "(sig_strikes_landed)::double precision / NULLIF(sig_strikes_attempted, 0)"
    ),
    "sig_strike_defense": (
        "(sig_strikes_faced - sig_strikes_absorbed)::double precision / "
        "NULLIF(sig_strikes_faced, 0)"
    ),
    "knockdowns_per_15": (
        "(900.0 * (knockdowns))::double precision / NULLIF(stats_seconds, 0)"
    ),
    "knockdowns_suffered_per_15": (
        "(900.0 * (knockdowns_suffered))::double precision / NULLIF(stats_seconds, 0)"
    ),
    "sig_strikes_attempted_per_min": (
        "(60.0 * (sig_strikes_attempted))::double precision / NULLIF(stats_seconds, 0)"
    ),
    "head_strike_accuracy": (
        "(head_landed)::double precision / NULLIF(head_attempted, 0)"
    ),
    "takedowns_per_15": (
        "(900.0 * (takedowns_landed))::double precision / NULLIF(stats_seconds, 0)"
    ),
    "takedown_attempts_per_15": (
        "(900.0 * (takedowns_attempted))::double precision / NULLIF(stats_seconds, 0)"
    ),
    "takedown_accuracy": (
        "(takedowns_landed)::double precision / NULLIF(takedowns_attempted, 0)"
    ),
    "takedown_defense": (
        "(takedowns_faced - takedowns_conceded)::double precision / NULLIF(takedowns_faced, "
        "0)"
    ),
    "control_fraction": (
        "(control_seconds)::double precision / NULLIF(control_measured_seconds, 0)"
    ),
    "control_differential": (
        "(control_seconds - opponent_control_seconds)::double precision / "
        "NULLIF(control_measured_seconds, 0)"
    ),
    "submission_attempts_per_15": (
        "(900.0 * (submission_attempts))::double precision / NULLIF(stats_seconds, 0)"
    ),
    "reversals_per_15": (
        "(900.0 * (reversals))::double precision / NULLIF(stats_seconds, 0)"
    ),
    "last_3_win_rate": (
        "(last_3_wins)::double precision / NULLIF(LEAST(prior_fights, 3), 0)"
    ),
    "last_5_win_rate": (
        "(last_5_wins)::double precision / NULLIF(LEAST(prior_fights, 5), 0)"
    ),
    "last_3_sig_differential": (
        "(60.0 * (last_3_sig_landed - last_3_sig_absorbed))::double precision / "
        "NULLIF(last_3_stats_seconds, 0)"
    ),
    "last_3_takedown_defense": (
        "(last_3_takedowns_faced - last_3_takedowns_conceded)::double precision / "
        "NULLIF(last_3_takedowns_faced, 0)"
    ),
    "ko_win_rate": (
        "(ko_wins)::double precision / NULLIF(prior_fights, 0)"
    ),
    "submission_win_rate": (
        "(submission_wins)::double precision / NULLIF(prior_fights, 0)"
    ),
    "finish_rate": (
        "(ko_wins + submission_wins)::double precision / NULLIF(prior_fights, 0)"
    ),
    "ko_loss_rate": (
        "(ko_losses)::double precision / NULLIF(prior_fights, 0)"
    ),
    "submission_loss_rate": (
        "(submission_losses)::double precision / NULLIF(prior_fights, 0)"
    ),
    "avg_fight_seconds": (
        "(fight_seconds)::double precision / NULLIF(prior_appearances, 0)"
    ),
    "avg_opponent_elo": (
        "(opponent_elo_sum)::double precision / NULLIF(rated_opponents, 0)"
    ),
}

CHECKS = {
    "ck_feature_snapshots_v2_experience_counts": (
        "prior_appearances >= 0 AND fight_seconds >= 0 AND stats_seconds >= 0"
    ),
    "ck_feature_snapshots_v2_exposure": (
        "prior_appearances >= prior_fights AND stats_seconds <= fight_seconds AND "
        "((prior_fights = 0) OR abs(prior_win_rate - prior_wins::float8 / "
        "NULLIF(prior_fights, 0)) < 1e-12 OR prior_appearances IS NULL) AND "
        "control_measured_seconds <= stats_seconds AND last_3_stats_seconds <= "
        "stats_seconds AND fights_last_365_days <= prior_appearances AND (prior_appearances "
        "= 0) = (fight_seconds = 0) AND (prior_appearances = 0) = (last_fight_date IS NULL)"
    ),
    "ck_feature_snapshots_v2_finish_counts": (
        "ko_wins >= 0 AND submission_wins >= 0 AND ko_losses >= 0 AND submission_losses >= "
        "0 AND doctor_stoppage_wins >= 0 AND doctor_stoppage_losses >= 0"
    ),
    "ck_feature_snapshots_v2_finishes": (
        "ko_wins + submission_wins + doctor_stoppage_wins <= prior_wins AND ko_losses + "
        "submission_losses + doctor_stoppage_losses <= prior_losses"
    ),
    "ck_feature_snapshots_v2_form": (
        "last_3_wins <= LEAST(3, prior_wins) AND last_5_wins <= LEAST(5, prior_wins) AND "
        "last_3_wins <= last_5_wins AND last_5_wins - last_3_wins <= 2 AND LEAST(3, "
        "prior_fights) - last_3_wins <= prior_losses AND LEAST(5, prior_fights) - "
        "last_5_wins <= prior_losses AND win_streak <= prior_wins AND loss_streak <= "
        "prior_losses AND (win_streak = 0 OR loss_streak = 0)"
    ),
    "ck_feature_snapshots_v2_grappling": (
        "takedowns_landed <= takedowns_attempted AND takedowns_conceded <= takedowns_faced "
        "AND control_seconds + opponent_control_seconds <= control_measured_seconds AND "
        "last_3_takedowns_conceded <= last_3_takedowns_faced AND last_3_takedowns_conceded "
        "<= takedowns_conceded AND last_3_takedowns_faced <= takedowns_faced"
    ),
    "ck_feature_snapshots_v2_grappling_counts": (
        "takedowns_landed >= 0 AND takedowns_attempted >= 0 AND takedowns_conceded >= 0 AND "
        "takedowns_faced >= 0 AND control_seconds >= 0 AND opponent_control_seconds >= 0 "
        "AND control_measured_seconds >= 0 AND submission_attempts >= 0 AND reversals >= 0"
    ),
    "ck_feature_snapshots_v2_inputs": (
        "num_nonnulls(prior_appearances, fight_seconds, stats_seconds, sig_strikes_landed, "
        "sig_strikes_attempted, sig_strikes_absorbed, sig_strikes_faced, head_landed, "
        "head_attempted, knockdowns, knockdowns_suffered, takedowns_landed, "
        "takedowns_attempted, takedowns_conceded, takedowns_faced, control_seconds, "
        "opponent_control_seconds, control_measured_seconds, submission_attempts, "
        "reversals, last_3_wins, last_5_wins, win_streak, loss_streak, "
        "last_3_stats_seconds, last_3_sig_landed, last_3_sig_absorbed, "
        "last_3_takedowns_faced, last_3_takedowns_conceded, fights_last_365_days, ko_wins, "
        "submission_wins, ko_losses, submission_losses, doctor_stoppage_wins, "
        "doctor_stoppage_losses, elo_rating, opponent_elo_sum, rated_opponents) = CASE WHEN "
        "feature_version = 'phase6-expanded-v2' THEN 39 ELSE 0 END"
    ),
    "ck_feature_snapshots_v2_rating_counts": (
        "rated_opponents >= 0"
    ),
    "ck_feature_snapshots_v2_ratings": (
        "rated_opponents <= prior_appearances AND (rated_opponents > 0 OR opponent_elo_sum "
        "= 0) AND abs(elo_rating) < 'Infinity'::float8 AND abs(opponent_elo_sum) < "
        "'Infinity'::float8 AND (prior_appearances > 0 OR elo_rating = 1500)"
    ),
    "ck_feature_snapshots_v2_recent_counts": (
        "last_3_wins >= 0 AND last_5_wins >= 0 AND win_streak >= 0 AND loss_streak >= 0 AND "
        "last_3_stats_seconds >= 0 AND last_3_sig_landed >= 0 AND last_3_sig_absorbed >= 0 "
        "AND last_3_takedowns_faced >= 0 AND last_3_takedowns_conceded >= 0 AND "
        "fights_last_365_days >= 0"
    ),
    "ck_feature_snapshots_v2_significant_counts": (
        "sig_strikes_landed >= 0 AND sig_strikes_attempted >= 0 AND sig_strikes_absorbed >= "
        "0 AND sig_strikes_faced >= 0 AND head_landed >= 0 AND head_attempted >= 0 AND "
        "knockdowns >= 0 AND knockdowns_suffered >= 0"
    ),
    "ck_feature_snapshots_v2_striking": (
        "sig_strikes_landed <= sig_strikes_attempted AND sig_strikes_absorbed <= "
        "sig_strikes_faced AND head_landed <= head_attempted AND head_landed <= "
        "sig_strikes_landed AND head_attempted <= sig_strikes_attempted AND "
        "last_3_sig_landed <= sig_strikes_landed AND last_3_sig_absorbed <= "
        "sig_strikes_absorbed"
    ),
    "ck_feature_snapshots_v2_zero_exposure": (
        "(stats_seconds > 0 OR (sig_strikes_landed = 0 AND sig_strikes_attempted = 0 AND "
        "sig_strikes_absorbed = 0 AND sig_strikes_faced = 0 AND head_landed = 0 AND "
        "head_attempted = 0 AND knockdowns = 0 AND knockdowns_suffered = 0 AND "
        "takedowns_attempted = 0 AND takedowns_faced = 0 AND submission_attempts = 0 AND "
        "reversals = 0)) AND (last_3_stats_seconds > 0 OR (last_3_sig_landed = 0 AND "
        "last_3_sig_absorbed = 0 AND last_3_takedowns_faced = 0))"
    ),
}


def upgrade():
    for name in COUNTS:
        op.add_column("feature_snapshots", sa.Column(name, sa.Integer()))
    for name in RATINGS:
        op.add_column("feature_snapshots", sa.Column(name, sa.Float()))

    # One ALTER lets PostgreSQL materialize all generated values and validate
    # all checks in a single table rewrite. These are fixed revision constants.
    additions = []
    for name, formula in GENERATED.items():
        expression = f"CASE WHEN feature_version = 'phase6-expanded-v2' THEN {formula} END"
        additions.append(f"ADD COLUMN {name} double precision GENERATED ALWAYS AS ({expression}) STORED")

    for name, condition in CHECKS.items():
        additions.append(f"ADD CONSTRAINT {name} CHECK ({condition})")

    op.execute("ALTER TABLE feature_snapshots " + ", ".join(additions))


def downgrade():
    # Do not leave rows labelled v2 after removing their statistical inputs.
    op.execute("""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM feature_snapshots WHERE feature_version = 'phase6-expanded-v2') THEN
                RAISE EXCEPTION 'Archive and remove v2 snapshots before downgrading';
            END IF;
        END $$;
    """)
    for name in CHECKS:
        op.drop_constraint(op.f(name), "feature_snapshots", type_="check")
    for name in (*GENERATED, *RATINGS, *COUNTS):
        op.drop_column("feature_snapshots", name)
