"""Prepare the A03 catalog once per published v2 batch, outside request handling."""
from datetime import timedelta

import numpy as np
import pandas as pd
from sqlalchemy import func, select

from database.catalog import STAT_FIELDS
from database.models import Bout, Event, EXPANDED_VERSION, FeatureSnapshot, Fighter
from database.queries import published_revision
from ingestion.cleaning import CORRECTIONS
from production_config import FEATURES, FEATURE_VERSION
from training.adjusted_history import build_adjusted_history
from training.aggregation import build_fighter_bout_stats
from training.performance import KEYS, TOTALS, build_performance_history
from weight_adjustment import latest_divisions
from training.smoothing import DEFAULT_STRENGTHS, RateSmoother, rate_inputs


def serving_frame(latest, bouts, priors, *, as_of):
    """Check published totals and apply the model's frozen, training-only priors."""
    cutoff = pd.Timestamp(as_of)
    if latest.empty or not latest.as_of_date.eq(cutoff).all():
        raise ValueError("Incomplete expanded snapshots. Run python -m database.expanded_snapshots.")
    if not latest.data_through.eq(cutoff - pd.Timedelta(days=1)).all():
        raise ValueError("Inconsistent v2 snapshot coverage.")
    if (latest.last_fight_date >= cutoff).any():
        raise ValueError("Latest fight must precede the snapshot cutoff.")

    # Rebuild only the paired counts needed for each historical opponent.
    history = build_performance_history(bouts, as_of=cutoff)
    expected = history.loc[history.as_of_date == cutoff].set_index("fighter_id")[TOTALS].sort_index()
    actual = latest.set_index("fighter_id")[TOTALS].sort_index()
    if not actual.index.equals(expected.index) or not np.array_equal(actual.to_numpy(), expected.to_numpy()):
        raise ValueError("Missing or stale expanded snapshots. Run python -m database.expanded_snapshots.")

    adjusted = build_adjusted_history(bouts, history, as_of=cutoff)
    combined = latest.merge(adjusted, on=KEYS, how="left", validate="one_to_one")
    required = {name for name, *_ in rate_inputs(combined)}
    if set(priors) != required or not np.isfinite(list(priors.values())).all():
        raise ValueError("Incomplete or invalid training priors.")
    smoother = RateSmoother(**{unit: value * 2 for unit, value in DEFAULT_STRENGTHS.items()})
    smoother.priors_ = pd.DataFrame([priors], index=[cutoff])
    return smoother.transform(combined)


def build_serving_catalog(connection, priors):
    """Read a consistent published batch inside the caller's repeatable-read transaction."""
    through = connection.scalar(select(func.max(Event.event_date)).select_from(Event).join(Bout))
    if through is None:
        raise ValueError("No fight history available.")
    cutoff = through + timedelta(days=1)
    query = (
        select(Fighter.ufcstats_id, Fighter.name, Fighter.profile_url, FeatureSnapshot.__table__)
        .join_from(FeatureSnapshot, Fighter, Fighter.id == FeatureSnapshot.fighter_id)
        .where(FeatureSnapshot.feature_version == EXPANDED_VERSION, FeatureSnapshot.as_of_date == cutoff)
        .order_by(Fighter.ufcstats_id)
    )
    latest = pd.read_sql(query, connection, parse_dates=["as_of_date", "data_through", "last_fight_date"])
    bouts = build_fighter_bout_stats(connection, before=cutoff)
    frame = serving_frame(latest, bouts, priors, as_of=cutoff)
    labels = {rule["profile_id"]: rule["fighter_key"] for rule in CORRECTIONS["weight_class_identities"]}
    divisions = latest_divisions(bouts)
    fighters = []
    for row in frame.to_dict("records"):
        fighter_id = row["ufcstats_id"]
        previous = row["last_fight_date"]
        weight_class, recorded = divisions.get(row["fighter_id"], (None, None))
        stats = {field: optional_number(row[field]) for field in STAT_FIELDS}
        performance = {field: optional_number(row[field]) for field in FEATURES}
        model_stats = {}
        for field in FEATURES:
            value = row.get("smoothed_" + field, row[field])
            model_stats[field] = optional_number(value)
        fighters.append({
            "id": fighter_id,
            "name": row["name"],
            "label": labels.get(fighter_id, row["name"]),
            "aliases": [row["name"]],
            "profile_url": row["profile_url"],
            "last_fight_date": previous.date().isoformat() if pd.notna(previous) else None,
            "weight_class": weight_class,
            "weight_class_date": recorded,
            "stats": stats,
            "performance": performance,
            "model_stats": model_stats,
            "prediction_eligible": row["prediction_eligible"],
            "data_quality_flags": row["data_quality_flags"],
        })

    return {
        "revision": connection.scalar(published_revision()),
        "schema_version": 2,
        "feature_version": FEATURE_VERSION,
        "feature_as_of": cutoff.isoformat(),
        "data_through": through.isoformat(),
        "fighters": fighters,
    }


def optional_number(value):
    if pd.isna(value):
        return None
    if not np.isfinite(value):
        raise ValueError("Nonfinite serving statistic.")
    return value
