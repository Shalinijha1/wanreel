"""The data WanReel works with: a film is an ordered list of shots."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_FILM_SECONDS = 24 * 3600.0
MAX_PROMPT_CHARS = 2000
MIN_SHOT_SECONDS = 1.0
MAX_SHOT_SECONDS = MAX_FILM_SECONDS
MAX_SHOTS = int(MAX_FILM_SECONDS / MIN_SHOT_SECONDS)
MAX_SEED = 2**31 - 1


class Shape(StrEnum):
    LANDSCAPE = "landscape"
    PORTRAIT = "portrait"


class Quality(StrEnum):
    DRAFT = "draft"
    FINAL = "final"


class Status(StrEnum):
    QUEUED = "queued"
    RENDERING = "rendering"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


ACTIVE = frozenset({Status.QUEUED, Status.RENDERING})


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def now() -> datetime:
    return datetime.now(UTC)


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class ShotDraft(Frozen):
    """What a person (or the director) writes before anything is rendered."""

    title: str = Field(default="", max_length=80)
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    seconds: float = Field(default=4.0, ge=MIN_SHOT_SECONDS, le=MAX_SHOT_SECONDS)
    continues_previous: bool = False

    @field_validator("prompt")
    @classmethod
    def _prompt_has_words(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Describe what happens in the shot.")
        return stripped


class Shot(ShotDraft):
    status: Status = Status.QUEUED
    progress: float | None = 0.0
    message: str = "Waiting"
    seed: int = 0
    take: int = 0
    clip: str | None = None
    poster: str | None = None
    error: str | None = None


class FilmRequest(Frozen):
    title: str = Field(default="Untitled film", max_length=80)
    engine: str
    model: str
    shape: Shape = Shape.LANDSCAPE
    quality: Quality = Quality.DRAFT
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)
    image: str | None = Field(default=None, description="Upload id for the first frame")
    shots: tuple[ShotDraft, ...] = Field(min_length=1, max_length=MAX_SHOTS)


class Film(Frozen):
    id: str = Field(default_factory=new_id)
    title: str
    engine: str
    model: str
    shape: Shape
    quality: Quality
    image: str | None = None
    created_at: datetime = Field(default_factory=now)
    status: Status = Status.QUEUED
    message: str = "Waiting"
    video: str | None = None
    shots: tuple[Shot, ...]

    def with_shot(self, index: int, **changes: object) -> Film:
        """Return a copy of the film with one shot changed."""
        shot = self.shots[index].model_copy(update=changes)
        shots = (*self.shots[:index], shot, *self.shots[index + 1 :])
        return self.model_copy(update={"shots": shots})

    def chain_from(self, index: int) -> tuple[int, ...]:
        """The shot plus every later shot that carries straight on from it.

        A continued shot starts on the last frame of the one before, so a new
        take of a shot makes the ones chained to it out of date.
        """
        last = index
        while last + 1 < len(self.shots) and self.shots[last + 1].continues_previous:
            last += 1
        return tuple(range(index, last + 1))
