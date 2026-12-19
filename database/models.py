"""PostgreSQL schema for recorded bouts, pre-fight features and model evaluation."""
from datetime import date, datetime

from sqlalchemy import (
    BigInteger, CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, Identity,
    Index, MetaData, String, UniqueConstraint, func, text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention={
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "uq": "uq_%(table_name)s_%(column_0_name)s",
        "pk": "pk_%(table_name)s",
        "ix": "ix_%(table_name)s_%(column_0_name)s",
    })


def primary_id():
    return mapped_column(BigInteger, Identity(), primary_key=True)


def timestamp():
    return mapped_column(DateTime(timezone=True), server_default=func.now())


class Fighter(Base):
    __tablename__ = "fighters"

    id: Mapped[int] = primary_id()
    ufcstats_id: Mapped[str | None] = mapped_column(String(16), unique=True)
    provisional_key: Mapped[str | None] = mapped_column(unique=True)
    name: Mapped[str] = mapped_column(index=True)
    date_of_birth: Mapped[date | None]
    height_inches: Mapped[float | None]
    reach_inches: Mapped[float | None]
    weight_lbs: Mapped[float | None]
    stance: Mapped[str | None]
    profile_url: Mapped[str | None] = mapped_column(unique=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    appearances: Mapped[list["BoutFighter"]] = relationship(back_populates="fighter")
    snapshots: Mapped[list["FeatureSnapshot"]] = relationship(back_populates="fighter")

    __table_args__ = (
        CheckConstraint("num_nonnulls(ufcstats_id, provisional_key) = 1", name="one_identity"),
        CheckConstraint("ufcstats_id ~ '^[0-9a-f]{16}$'", name="source_id"),
        CheckConstraint("height_inches > 0 AND reach_inches > 0 AND weight_lbs > 0", name="measurements"),
    )


class Event(Base):
    __tablename__ = "events"

    id: Mapped[int] = primary_id()
    ufcstats_id: Mapped[str] = mapped_column(String(16), unique=True)
    name: Mapped[str]
    event_date: Mapped[date] = mapped_column(index=True)
    location: Mapped[str | None]
    event_url: Mapped[str] = mapped_column(unique=True)

    bouts: Mapped[list["Bout"]] = relationship(back_populates="event")


class Bout(Base):
    __tablename__ = "bouts"

    id: Mapped[int] = primary_id()
    ufcstats_id: Mapped[str] = mapped_column(String(16), unique=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id"), index=True)
    weight_class: Mapped[str]
    outcome_type: Mapped[str]
    method: Mapped[str | None]
    ending_round: Mapped[int | None]
    ending_time_seconds: Mapped[int | None]
    time_format: Mapped[str | None]
    referee: Mapped[str | None]
    details: Mapped[str | None]
    fight_url: Mapped[str] = mapped_column(unique=True)

    event: Mapped[Event] = relationship(back_populates="bouts")
    participants: Mapped[list["BoutFighter"]] = relationship(back_populates="bout")

    __table_args__ = (
        CheckConstraint("outcome_type IN ('DECISIVE','DRAW','NO_CONTEST')", name="outcome"),
        CheckConstraint("ending_round > 0 AND ending_time_seconds >= 0", name="duration"),
    )


class BoutFighter(Base):
    __tablename__ = "bout_fighters"

    bout_id: Mapped[int] = mapped_column(ForeignKey("bouts.id"), primary_key=True)
    fighter_id: Mapped[int] = mapped_column(ForeignKey("fighters.id"), primary_key=True, index=True)
    side: Mapped[str] = mapped_column(String(1))
    result: Mapped[str]

    fighter: Mapped[Fighter] = relationship(back_populates="appearances")
    bout: Mapped[Bout] = relationship(back_populates="participants")
    rounds: Mapped[list["RoundStats"]] = relationship(back_populates="appearance")

    __table_args__ = (
        UniqueConstraint("bout_id", "side"),
        CheckConstraint("side IN ('A','B')", name="side"),
        CheckConstraint("result IN ('WIN','LOSS','DRAW','NO_CONTEST')", name="result"),
    )


class RoundStats(Base):
    __tablename__ = "round_stats"

    bout_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    fighter_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    round_number: Mapped[int] = mapped_column(primary_key=True)
    knockdowns: Mapped[int | None]
    submission_attempts: Mapped[int | None]
    reversals: Mapped[int | None]
    control_seconds: Mapped[int | None]
    sig_strikes_landed: Mapped[int | None]
    sig_strikes_attempted: Mapped[int | None]
    total_strikes_landed: Mapped[int | None]
    total_strikes_attempted: Mapped[int | None]
    takedowns_landed: Mapped[int | None]
    takedowns_attempted: Mapped[int | None]
    head_landed: Mapped[int | None]
    head_attempted: Mapped[int | None]
    body_landed: Mapped[int | None]
    body_attempted: Mapped[int | None]
    leg_landed: Mapped[int | None]
    leg_attempted: Mapped[int | None]
    distance_landed: Mapped[int | None]
    distance_attempted: Mapped[int | None]
    clinch_landed: Mapped[int | None]
    clinch_attempted: Mapped[int | None]
    ground_landed: Mapped[int | None]
    ground_attempted: Mapped[int | None]

    appearance: Mapped[BoutFighter] = relationship(back_populates="rounds")

    __table_args__ = (
        ForeignKeyConstraint(
            ["bout_id", "fighter_id"],
            ["bout_fighters.bout_id", "bout_fighters.fighter_id"],
        ),
        CheckConstraint("round_number > 0 AND control_seconds >= 0", name="round_time"),
        CheckConstraint(
            "knockdowns >= 0 AND reversals >= 0 AND submission_attempts >= 0",
            name="counts",
        ),
        CheckConstraint(
            "sig_strikes_landed >= 0 AND sig_strikes_attempted >= 0 "
            "AND sig_strikes_landed <= sig_strikes_attempted",
            name="sig_strikes",
        ),
        CheckConstraint(
            "total_strikes_landed >= 0 AND total_strikes_attempted >= 0 "
            "AND total_strikes_landed <= total_strikes_attempted",
            name="total_strikes",
        ),
        CheckConstraint(
            "takedowns_landed >= 0 AND takedowns_attempted >= 0 "
            "AND takedowns_landed <= takedowns_attempted",
            name="takedowns",
        ),
        CheckConstraint(
            "head_landed >= 0 AND head_attempted >= 0 "
            "AND head_landed <= head_attempted",
            name="head",
        ),
        CheckConstraint(
            "body_landed >= 0 AND body_attempted >= 0 "
            "AND body_landed <= body_attempted",
            name="body",
        ),
        CheckConstraint(
            "leg_landed >= 0 AND leg_attempted >= 0 "
            "AND leg_landed <= leg_attempted",
            name="leg",
        ),
        CheckConstraint(
            "distance_landed >= 0 AND distance_attempted >= 0 "
            "AND distance_landed <= distance_attempted",
            name="distance",
        ),
        CheckConstraint(
            "clinch_landed >= 0 AND clinch_attempted >= 0 "
            "AND clinch_landed <= clinch_attempted",
            name="clinch",
        ),
        CheckConstraint(
            "ground_landed >= 0 AND ground_attempted >= 0 "
            "AND ground_landed <= ground_attempted",
            name="ground",
        ),
    )


class FeatureSnapshot(Base):
    __tablename__ = "feature_snapshots"

    fighter_id: Mapped[int] = mapped_column(ForeignKey("fighters.id"), primary_key=True)
    as_of_date: Mapped[date] = mapped_column(primary_key=True)
    feature_version: Mapped[str] = mapped_column(primary_key=True)
    data_through: Mapped[date]
    age_years: Mapped[float | None]
    height_inches: Mapped[float | None]
    reach_inches: Mapped[float | None]
    prior_fights: Mapped[int]
    prior_wins: Mapped[int]
    prior_losses: Mapped[int]
    prior_win_rate: Mapped[float | None]
    last_fight_date: Mapped[date | None]
    days_since_last_fight: Mapped[int | None]
    prediction_eligible: Mapped[bool]
    data_quality_flags: Mapped[list[str]] = mapped_column(ARRAY(String), server_default="{}")
    created_at: Mapped[datetime] = timestamp()

    fighter: Mapped[Fighter] = relationship(back_populates="snapshots")

    __table_args__ = (
        Index("ix_snapshot_version_date", "feature_version", "as_of_date"),
        CheckConstraint("data_through < as_of_date AND last_fight_date <= data_through", name="past_only"),
        CheckConstraint(
            "prior_wins >= 0 AND prior_losses >= 0 AND prior_fights = prior_wins + prior_losses",
            name="record",
        ),
        CheckConstraint(
            "(prior_fights = 0 AND prior_win_rate IS NULL) OR "
            "(prior_fights > 0 AND prior_win_rate IS NOT NULL AND prior_win_rate BETWEEN 0 AND 1)",
            name="win_rate",
        ),
        CheckConstraint(
            "days_since_last_fight IS NOT DISTINCT FROM (as_of_date - last_fight_date)",
            name="inactivity",
        ),
        CheckConstraint("age_years > 0 AND height_inches > 0 AND reach_inches > 0", name="measurements"),
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = primary_id()
    version: Mapped[str] = mapped_column(unique=True)
    algorithm: Mapped[str]
    feature_version: Mapped[str]
    feature_columns: Mapped[list[str]] = mapped_column(ARRAY(String))
    hyperparameters: Mapped[dict] = mapped_column(JSONB)
    dependency_versions: Mapped[dict] = mapped_column(JSONB)
    training_start: Mapped[date]
    training_end: Mapped[date]
    training_fights: Mapped[int]
    artifact_path: Mapped[str]
    artifact_sha256: Mapped[str]
    dataset_sha256: Mapped[str]
    is_active: Mapped[bool] = mapped_column(server_default="false")
    created_at: Mapped[datetime] = timestamp()

    evaluations: Mapped[list["ModelEvaluation"]] = relationship(back_populates="model")

    __table_args__ = (
        Index("uq_active_model", "is_active", unique=True, postgresql_where=text("is_active")),
        CheckConstraint("training_start <= training_end AND training_fights > 0", name="training"),
        CheckConstraint("cardinality(feature_columns) > 0", name="features"),
        CheckConstraint(
            "artifact_sha256 ~ '^[0-9a-f]{64}$' AND dataset_sha256 ~ '^[0-9a-f]{64}$'",
            name="hashes",
        ),
    )


class ModelEvaluation(Base):
    __tablename__ = "model_evaluations"

    id: Mapped[int] = primary_id()
    model_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), index=True)
    evaluation_type: Mapped[str]
    test_start: Mapped[date]
    test_end: Mapped[date]
    test_fights: Mapped[int]
    evaluation_rows: Mapped[int]
    accuracy: Mapped[float]
    log_loss: Mapped[float]
    brier_score: Mapped[float]
    roc_auc: Mapped[float | None]
    baseline_metrics: Mapped[dict | None] = mapped_column(JSONB)
    calibration: Mapped[list | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = timestamp()

    model: Mapped[ModelVersion] = relationship(back_populates="evaluations")

    __table_args__ = (
        CheckConstraint("test_start <= test_end AND test_fights > 0 AND evaluation_rows >= test_fights", name="sample"),
        CheckConstraint(
            "accuracy BETWEEN 0 AND 1 AND log_loss >= 0 "
            "AND brier_score BETWEEN 0 AND 1 AND roc_auc BETWEEN 0 AND 1",
            name="metrics",
        ),
    )


class ImportRun(Base):
    __tablename__ = "import_runs"

    id: Mapped[int] = primary_id()
    started_at: Mapped[datetime] = timestamp()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str]
    source_hashes: Mapped[dict] = mapped_column(JSONB)
    rows_inserted: Mapped[int] = mapped_column(server_default="0")
    rows_updated: Mapped[int] = mapped_column(server_default="0")
    rows_rejected: Mapped[int] = mapped_column(server_default="0")

    errors: Mapped[list["ImportErrorRecord"]] = relationship(back_populates="run")

    __table_args__ = (
        CheckConstraint("status IN ('RUNNING','COMPLETED','FAILED')", name="status"),
        CheckConstraint("finished_at >= started_at", name="duration"),
        CheckConstraint("rows_inserted >= 0 AND rows_updated >= 0 AND rows_rejected >= 0", name="counts"),
    )


class ImportErrorRecord(Base):
    __tablename__ = "import_errors"

    id: Mapped[int] = primary_id()
    import_run_id: Mapped[int] = mapped_column(ForeignKey("import_runs.id"), index=True)
    source_file: Mapped[str]
    source_row: Mapped[int | None]
    error_message: Mapped[str]
    raw_data: Mapped[dict | None] = mapped_column(JSONB)

    run: Mapped[ImportRun] = relationship(back_populates="errors")

    __table_args__ = (CheckConstraint("source_row > 0", name="row_number"),)
