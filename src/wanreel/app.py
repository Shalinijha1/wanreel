"""The web API and page."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from itertools import chain
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__
from .catalog import ModelSpec
from .config import Settings
from .director import SETUP_HINT, Director, DirectorError, Plan, Review
from .engines import build_engines
from .engines.base import Engine
from .lengths import LengthError, fit
from .models import (
    MAX_FILM_SECONDS,
    MAX_SHOTS,
    MIN_SHOT_SECONDS,
    Film,
    FilmRequest,
    Frozen,
    Shape,
    ShotDraft,
    Status,
)
from .store import BadImage, FilmStore
from .studio import NotFound, Studio, StudioError
from .video import VideoError

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
MAX_IDEA_CHARS = 20_000
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# Browsers cannot add this header to a request from another website without
# asking this server first, so requiring it stops other sites driving the app.
APP_HEADER = "x-wanreel"
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob:; media-src 'self'; object-src 'none'; "
        "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class PlanRequest(Frozen):
    idea: str = Field(min_length=1, max_length=MAX_IDEA_CHARS)
    engine: str
    model: str
    shape: Shape = Shape.LANDSCAPE
    image: str | None = None
    shots: tuple[ShotDraft, ...] = Field(default=(), max_length=MAX_SHOTS)
    note: str = Field(default="", max_length=2000)
    seconds: float | None = Field(default=None, ge=MIN_SHOT_SECONDS, le=MAX_FILM_SECONDS)


class FitRequest(Frozen):
    engine: str
    model: str
    seconds: float = Field(ge=MIN_SHOT_SECONDS, le=MAX_FILM_SECONDS)
    shots: tuple[ShotDraft, ...] = Field(min_length=1, max_length=MAX_SHOTS)


def _plan_lines(plans: Iterator[Plan]) -> Iterator[str]:
    """One JSON object per line: the plan so far, or why planning stopped early."""
    try:
        for plan in plans:
            yield plan.model_dump_json() + "\n"
    except (DirectorError, LengthError) as error:
        yield json.dumps({"error": str(error)}) + "\n"


def _model_info(model: ModelSpec) -> dict[str, Any]:
    return {
        "id": model.id,
        "label": model.label,
        "note": model.note,
        "max_seconds": model.max_seconds,
        "from_text": model.from_text,
        "from_image": model.from_image,
        "portrait": model.portrait,
    }


def _engine_info(engine: Engine) -> dict[str, Any]:
    state = engine.availability()
    return {
        "id": engine.id,
        "label": engine.label,
        "summary": engine.summary,
        "ready": state.ready,
        "detail": state.detail,
        "sends_data_to": engine.sends_data_to,
        "costs_money": engine.costs_money,
        "models": [_model_info(model) for model in engine.models],
    }


def create_app(
    settings: Settings,
    engines: dict[str, Engine] | None = None,
    director: Director | None = None,
) -> FastAPI:
    engines = engines if engines is not None else build_engines(settings)
    director = director or Director(settings.claude_model)
    store = FilmStore(settings.films_dir, settings.uploads_dir)
    studio = Studio(engines, store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        studio.start()
        yield
        studio.stop()

    # The built-in API pages run scripts from another website, so they stay off.
    app = FastAPI(
        title="WanReel", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None
    )
    app.state.studio = studio

    @app.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method not in SAFE_METHODS and APP_HEADER not in request.headers:
            return JSONResponse({"detail": f"Missing the {APP_HEADER} header."}, status_code=403)
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))

    @app.exception_handler(StudioError)
    async def studio_error(_request: Request, error: StudioError) -> JSONResponse:
        code = 404 if isinstance(error, NotFound) else 409
        return JSONResponse({"detail": str(error)}, status_code=code)

    @app.exception_handler(DirectorError)
    async def director_error(_request: Request, error: DirectorError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=502)

    @app.exception_handler(LengthError)
    async def length_error(_request: Request, error: LengthError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.exception_handler(VideoError)
    async def video_error(_request: Request, error: VideoError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=500)

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        ready = director.ready()
        return {
            "version": __version__,
            "director": {"ready": ready, "detail": "" if ready else SETUP_HINT},
            "engines": [_engine_info(engine) for engine in engines.values()],
        }

    @app.post("/api/uploads", status_code=201)
    def upload(file: Annotated[UploadFile, File()]) -> dict[str, str]:
        content = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "That picture is larger than 20 MB.")
        try:
            return {"id": store.add_upload(content)}
        except BadImage as error:
            raise HTTPException(415, str(error)) from error

    def find_model(engine_id: str, model_id: str) -> ModelSpec:
        engine = engines.get(engine_id)
        model = next((m for m in engine.models if m.id == model_id), None) if engine else None
        if model is None:
            raise StudioError("Choose where to render from the list.")
        return model

    @app.post("/api/fit")
    def fit_shots(request: FitRequest) -> tuple[ShotDraft, ...]:
        model = find_model(request.engine, request.model)
        return fit(request.shots, request.seconds, model)

    @app.post("/api/plan")
    def plan(request: PlanRequest) -> StreamingResponse:
        model = find_model(request.engine, request.model)
        image = store.upload(request.image) if request.image else None
        if request.image and image is None:
            raise StudioError("The first-frame picture is missing. Add it again.")
        plans = director.plan(
            request.idea,
            model,
            request.shape,
            image,
            request.shots,
            request.note,
            request.seconds,
        )
        # Wait for the first step, so that a failure there gets a normal error status.
        first = next(plans)
        lines = _plan_lines(chain([first], plans))
        return StreamingResponse(lines, media_type="application/x-ndjson")

    @app.get("/api/films")
    def films() -> tuple[Film, ...]:
        return studio.films()

    @app.post("/api/films", status_code=201)
    def create_film(request: FilmRequest) -> Film:
        return studio.create(request)

    @app.get("/api/films/{film_id}")
    def film(film_id: str) -> Film:
        return studio.film(film_id)

    @app.delete("/api/films/{film_id}", status_code=204)
    def delete_film(film_id: str) -> None:
        studio.delete(film_id)

    @app.post("/api/films/{film_id}/cancel")
    def cancel_film(film_id: str) -> Film:
        return studio.cancel(film_id)

    @app.post("/api/films/{film_id}/resume")
    def resume_film(film_id: str) -> Film:
        return studio.resume(film_id)

    @app.post("/api/films/{film_id}/shots/{number}/retake")
    def retake(film_id: str, number: int, draft: ShotDraft | None = None) -> Film:
        return studio.retake(film_id, number - 1, draft)

    @app.post("/api/films/{film_id}/shots/{number}/review")
    def review(film_id: str, number: int) -> Review:
        shots = studio.film(film_id).shots
        shot = shots[number - 1] if 1 <= number <= len(shots) else None
        clip = store.media(film_id, shot.clip) if shot and shot.clip else None
        if shot is None or clip is None:
            raise NotFound("That shot has not been rendered yet.")
        if shot.status is not Status.DONE:
            raise StudioError("The words changed since this take. Retake the shot first.")
        return director.review(shot, clip)

    @app.get("/media/{film_id}/{name}")
    def media(film_id: str, name: str) -> FileResponse:
        path = store.media(film_id, name)
        if path is None:
            raise HTTPException(404, "That file does not exist.")
        return FileResponse(path)

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="page")
    return app
