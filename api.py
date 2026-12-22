"""
FastAPI interface for current saved UFC predictor
Run: python -m uvicorn api:app --reload
"""
import asyncio
import joblib
import production_config as production
import logging
from contextlib import asynccontextmanager, suppress
from datetime import date
import hashlib
import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from sqlalchemy.exc import SQLAlchemyError

from database.serving_snapshots import build_serving_catalog
from serving import ExpandedPredictor
from database.catalog import build_catalog_from_db
from database.connection import get_engine
from database.queries import published_revision
from fighters import FEATURE_VERSION, FighterPredictor
from model_config import FEATURE_COLUMNS, MODEL_PATH, MODEL_VERSION

API_PREFIX = "/api/v1"
FighterId = Annotated[str, Field(strict=True, pattern=r"^[0-9a-f]{16}$")]
Probability = Annotated[float, Field(ge=0, le=1)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fighter_a_id: FighterId
    fighter_b_id: FighterId


class FighterStats(BaseModel):
    age_years: float | None
    height_inches: float | None
    reach_inches: float | None
    prior_fights: int
    prior_wins: int
    prior_losses: int
    prior_win_rate: Probability | None
    days_since_last_fight: float | None


class FighterSummary(BaseModel):
    id: FighterId
    name: str
    label: str
    prediction_eligible: bool
    data_quality_flags: list[str]


class Fighter(FighterSummary):
    profile_url: str
    aliases: list[str]
    last_fight_date: date | None
    weight_class: str | None = None
    weight_class_date: date | None = None
    stats: FighterStats
    performance: dict[str, float | None] | None = None


class Coverage(BaseModel):
    feature_as_of: date
    data_through: date


class SearchResponse(Coverage):
    items: list[FighterSummary]


class FighterResponse(Coverage):
    fighter: Fighter


class Contribution(BaseModel):
    feature: str
    label: str
    log_odds: float
    imputed: bool


class Explanation(BaseModel):
    intercept: float
    contributions: list[Contribution]


class WeightAdjustment(BaseModel):
    applied: bool
    reason: Literal["applied", "below_threshold", "unknown", "incompatible", "boundary"]
    division_gap: int | None = Field(description="Signed division difference, positive when A is heavier")
    log_odds_shift: float = Field(description="Manual addition to fighter A's calibrated log odds")
    strength: float = Field(description="Upper limit on the absolute manual log-odds shift")
    threshold: int


class PredictionResponse(Coverage):
    model_fighter_a_probability: Probability | None = None
    model_fighter_b_probability: Probability | None = None
    weight_adjustment: WeightAdjustment | None = None
    explanation: Explanation | None = None
    fighter_a: Fighter
    fighter_b: Fighter
    fighter_a_probability: Probability
    fighter_b_probability: Probability
    features: dict[str, float | None]
    model_version: str
    feature_version: str
    estimate_type: str
    evaluation_url: str


class ModelResponse(Coverage):
    model_version: str
    feature_version: str
    feature_order: list[str]
    feature_units: list[str]
    feature_direction: str
    target: dict[str, str]
    dependencies: dict[str, str]
    split: dict[str, Any]
    evaluation: dict[str, Any]
    verification: dict[str, Any]


class HealthResponse(Coverage):
    status: Literal["ready"]
    model_version: str


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    detail: ErrorDetail


def fail(status, code, message):
    raise HTTPException(status_code=status, detail={"code": code, "message": message})


def load_database_catalog(*, current=None, priors=None):
    engine = get_engine()
    try:
        with engine.connect() as connection:
            if priors is not None:
                connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            if current is not None and connection.scalar(published_revision()) == current.catalog["revision"]:
                return None
            if priors is not None:
                return build_serving_catalog(connection, priors)
            return build_catalog_from_db(connection)
    finally:
        engine.dispose()


def validate_predictor(predictor):
    coverage = Coverage(**predictor.catalog)
    if coverage.data_through >= coverage.feature_as_of:
        raise ValueError("Snapshot must exclude results on or after feature_as_of.")
    if not predictor.fighters or len(predictor.fighters) != len(predictor.catalog["fighters"]):
        raise ValueError("Snapshot is empty or contains duplicate fighter IDs.")

    for fighter in predictor.fighters.values():
        Fighter.model_validate(fighter)
    return coverage


def refreshed_predictor(current):
    priors = getattr(current, "priors", None)
    catalog = load_database_catalog(current=current, priors=priors)
    if catalog is None:
        return current

    if priors is not None:
        candidate = ExpandedPredictor(catalog, current.model, priors)
    else:
        candidate = FighterPredictor(catalog=catalog, model=current.model)
    validate_predictor(candidate)
    return candidate


async def watch_updates(app, interval):
    while True:
        await asyncio.sleep(interval)
        try:
            # Swap one reference. In-flight requests keep their original predictor.
            app.state.predictor = await asyncio.to_thread(refreshed_predictor, app.state.predictor)
        except Exception:
            logging.exception("Snapshot refresh failed. Keeping the previous catalog and retrying.")


def create_app(*, snapshot_path=None, model_path=None, metadata_path=None,
               allowed_origins=None, refresh_seconds=60):
    # A legacy JSON catalog explicitly selects the six-input fixture contract.
    if model_path is None:
        model_path = MODEL_PATH if snapshot_path is not None else production.MODEL_PATH
    model_path = Path(model_path)
    legacy = snapshot_path is not None or model_path.resolve() == MODEL_PATH.resolve()
    version = MODEL_VERSION if legacy else production.MODEL_VERSION
    feature_version = FEATURE_VERSION if legacy else production.FEATURE_VERSION
    fields = FEATURE_COLUMNS if legacy else production.FEATURES
    metadata_path = Path(metadata_path) if metadata_path is not None else model_path.with_name("metadata.json")

    @asynccontextmanager
    async def lifespan(app):
        try:
            metadata = json.loads(metadata_path.read_text())

            if metadata["model_version"] != version or metadata["feature_version"] != feature_version:
                raise ValueError("Model/feature version mismatch.")
            if metadata["feature_order"] != list(fields):
                raise ValueError("Metadata feature order mismatch.")
            if hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata["artifact"]["sha256"]:
                raise ValueError("Model artifact does not match metadata. Regenerate them together.")
            
            if not legacy:
                priors = metadata["smoothing_priors"]
                catalog = load_database_catalog(priors=priors)
                predictor = ExpandedPredictor(catalog, joblib.load(model_path), priors)
            elif snapshot_path is None:
                catalog = load_database_catalog()
                predictor = FighterPredictor(catalog=catalog, model_path=model_path)
            else:
                # Explicit offline fixture for tests. Never fall back on a failed DB read.
                predictor = FighterPredictor(snapshot_path, model_path=model_path)

            coverage = validate_predictor(predictor)
            public_model = ModelResponse(**metadata, **coverage.model_dump())

        except SQLAlchemyError as error:
            raise RuntimeError(
                "Unable to load PostgreSQL snapshots. Check Docker, .env and Alembic migrations."
            ) from error
        except (OSError, ValueError, KeyError) as error:
            raise RuntimeError(
                "Unable to load serving artifacts. "
                f"check matching model, metadata, and snapshots. Cause: {error}"
            ) from error
        
        app.state.predictor = predictor
        app.state.model_info = public_model
        watcher = None
        if snapshot_path is None:
            watcher = asyncio.create_task(watch_updates(app, refresh_seconds))
        try:
            yield
        finally:
            if watcher is not None:
                watcher.cancel()
                with suppress(asyncio.CancelledError):
                    await watcher
            app.state.predictor = None
            app.state.model_info = None

    app = FastAPI(
        title="UFC Fight Outcome Predictor", version="0.2.0", lifespan=lifespan,
        description=f"Historical matchup estimates from the {len(fields)}-feature model",
        responses={status: {"model": ErrorResponse} for status in (404, 422, 503)},
    )

    app.state.predictor = None
    if allowed_origins is None:
        allowed_origins = [origin.strip() for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",") if origin.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=allowed_origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        # Do not echo arbitrary request values in error responses.
        messages = []
        for item in error.errors():
            if item["type"] == "extra_forbidden":
                messages.append("body: Unexpected field.")
                break
            if item["type"] == "json_invalid":
                messages.append("body: Invalid JSON.")
                break
            location = ".".join(map(str, item["loc"]))
            messages.append(f"{location}: {item['msg']}")
        return JSONResponse(status_code=422, content={"detail": {
            "code": "validation_error", "message": "; ".join(messages),
        }})

    def service():
        predictor = app.state.predictor
        if predictor is None:
            fail(503, "not_ready", "Model and fighter snapshots are not loaded.")

        return predictor

    def coverage_for(predictor):
        return Coverage(**predictor.catalog).model_dump()

    def fighter_by_id(predictor, fighter_id):
        fighter = predictor.fighters.get(fighter_id)
        if fighter is None:
            fail(404, "unknown_fighter", f"Unknown fighter ID: {fighter_id}")

        return fighter

    @app.get(API_PREFIX + "/health", response_model=HealthResponse)
    def health():
        predictor = service()
        return {"status": "ready", "model_version": version, **coverage_for(predictor)}

    @app.get(API_PREFIX + "/fighters", response_model=SearchResponse)
    def search_fighters(query: Annotated[str, Query(max_length=100)] = "", limit: Annotated[int, Query(ge=1, le=100)] = 20):
        predictor = service()
        return {"items": predictor.search(query, limit), **coverage_for(predictor)}

    @app.get(API_PREFIX + "/fighters/{fighter_id}", response_model=FighterResponse, response_model_exclude_unset=True)
    def fighter_details(fighter_id: FighterId):
        predictor = service()
        return {"fighter": fighter_by_id(predictor, fighter_id), **coverage_for(predictor)}

    @app.post(API_PREFIX + "/predictions", response_model=PredictionResponse, response_model_exclude_unset=True)
    def predict(body: PredictionRequest):
        predictor = service()
        a = fighter_by_id(predictor, body.fighter_a_id)
        b = fighter_by_id(predictor, body.fighter_b_id)

        if a["id"] == b["id"]:
            fail(422, "identical_fighters", "Choose two different fighters.")

        for fighter in (a, b):
            if not fighter["prediction_eligible"]:
                fail(422, "insufficient_history", f'{fighter["label"]} needs at least one recorded decisive fight.')
                
        return {**predictor.predict(a["id"], b["id"]),  "evaluation_url": API_PREFIX + "/models/current"}

    @app.get(API_PREFIX + "/models/current", response_model=ModelResponse)
    def current_model():
        predictor = service()
        return app.state.model_info.model_copy(update=coverage_for(predictor))

    return app

app = create_app()
