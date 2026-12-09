"""FastAPI interface to the existing saved UFC predictor.

Run: python -m uvicorn api:app --reload
"""
from contextlib import asynccontextmanager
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

from fighters import FEATURE_VERSION, SNAPSHOT_PATH, FighterPredictor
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
    stats: FighterStats


class Coverage(BaseModel):
    feature_as_of: date
    data_through: date


class SearchResponse(Coverage):
    items: list[FighterSummary]


class FighterResponse(Coverage):
    fighter: Fighter


class PredictionResponse(Coverage):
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


def create_app(*, snapshot_path=SNAPSHOT_PATH, model_path=MODEL_PATH,
               metadata_path=None, allowed_origins=None):
    model_path = Path(model_path)
    metadata_path = Path(metadata_path) if metadata_path is not None else model_path.with_name("metadata.json")

    @asynccontextmanager
    async def lifespan(app):
        # No source CSV reads or training: only load the prepared serving files.
        try:
            metadata = json.loads(metadata_path.read_text())
            if metadata["model_version"] != MODEL_VERSION or metadata["feature_version"] != FEATURE_VERSION:
                raise ValueError("Model/feature version mismatch.")
            if metadata["feature_order"] != list(FEATURE_COLUMNS):
                raise ValueError("Metadata feature order mismatch.")
            if hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata["artifact"]["sha256"]:
                raise ValueError("Model artifact does not match metadata. Regenerate them together.")
            predictor = FighterPredictor(snapshot_path, model_path=model_path)
            coverage = Coverage(**predictor.catalog)
            if coverage.data_through >= coverage.feature_as_of:
                raise ValueError("Snapshot must exclude results on or after feature_as_of.")
            if not predictor.fighters or len(predictor.fighters) != len(predictor.catalog["fighters"]):
                raise ValueError("Snapshot is empty or contains duplicate fighter IDs.")
            for fighter in predictor.fighters.values():
                Fighter.model_validate(fighter)
            # Validate the public evaluation response before declaring readiness.
            public_model = ModelResponse(**metadata, **coverage.model_dump())
        except (OSError, ValueError, KeyError) as error:
            raise RuntimeError(
                "Unable to load serving artifacts. Run train_model.py and fighters.py build; "
                f"check matching model, metadata, and snapshots. Cause: {error}"
            ) from error
        app.state.predictor = predictor
        app.state.model_info = public_model
        app.state.coverage = coverage.model_dump()
        try:
            yield
        finally:
            app.state.predictor = None
            app.state.model_info = None

    app = FastAPI(
        title="UFC Fight Outcome Predictor", version="0.1.0", lifespan=lifespan,
        description="Historical snapshot estimates from the existing six-feature model. No live data or active-fighter/weight-class filtering.",
        responses={status: {"model": ErrorResponse} for status in (404, 422, 503)},
    )
    app.state.predictor = None
    if allowed_origins is None:
        allowed_origins = [origin.strip() for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",") if origin.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=allowed_origins,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        # Do not echo arbitrary request values in error responses.
        messages = [f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": {
            "code": "validation_error", "message": "; ".join(messages),
        }})

    def service():
        predictor = app.state.predictor
        if predictor is None:
            fail(503, "not_ready", "Model and fighter snapshots are not loaded.")
        return predictor

    def fighter_by_id(predictor, fighter_id):
        fighter = predictor.fighters.get(fighter_id)
        if fighter is None:
            fail(404, "unknown_fighter", f"Unknown fighter ID: {fighter_id}")
        return fighter

    @app.get(API_PREFIX + "/health", response_model=HealthResponse)
    def health():
        service()
        return {"status": "ready", "model_version": MODEL_VERSION, **app.state.coverage}

    @app.get(API_PREFIX + "/fighters", response_model=SearchResponse)
    def search_fighters(query: Annotated[str, Query(max_length=100)] = "",
                        limit: Annotated[int, Query(ge=1, le=100)] = 20):
        return {"items": service().search(query, limit), **app.state.coverage}

    @app.get(API_PREFIX + "/fighters/{fighter_id}", response_model=FighterResponse)
    def fighter_details(fighter_id: FighterId):
        return {"fighter": fighter_by_id(service(), fighter_id), **app.state.coverage}

    @app.post(API_PREFIX + "/predictions", response_model=PredictionResponse)
    def predict(body: PredictionRequest):
        predictor = service()
        a = fighter_by_id(predictor, body.fighter_a_id)
        b = fighter_by_id(predictor, body.fighter_b_id)
        if a["id"] == b["id"]:
            fail(422, "identical_fighters", "Choose two different fighters.")
        for fighter in (a, b):
            if not fighter["prediction_eligible"]:
                fail(422, "insufficient_history",
                     f'{fighter["label"]} needs at least one recorded decisive fight.')
        return {**predictor.predict(a["id"], b["id"]),
                "evaluation_url": API_PREFIX + "/models/current"}

    @app.get(API_PREFIX + "/models/current", response_model=ModelResponse)
    def current_model():
        service()
        return app.state.model_info

    return app


app = create_app()
