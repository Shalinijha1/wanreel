"""What every video engine has to provide."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..catalog import ModelSpec

# progress(fraction from 0 to 1, or None when the engine cannot tell, short message)
Progress = Callable[[float | None, str], None]


class EngineError(Exception):
    """A failure with a message that is safe and useful to show to a person."""


class Cancelled(Exception):
    """The person asked to stop."""


@dataclass(frozen=True)
class RenderJob:
    model: ModelSpec
    prompt: str
    width: int
    height: int
    frames: int
    steps: int
    seed: int
    output: Path
    image: Path | None = None
    label: str = ""

    @property
    def seconds(self) -> float:
        return self.frames / self.model.fps


@dataclass(frozen=True)
class Availability:
    ready: bool
    detail: str


class Engine(Protocol):
    id: str
    label: str
    summary: str
    sends_data_to: str | None
    costs_money: bool
    models: tuple[ModelSpec, ...]

    def availability(self) -> Availability: ...

    def render(self, job: RenderJob, progress: Progress, cancel: threading.Event) -> None:
        """Write a playable video to `job.output`, or raise EngineError or Cancelled."""
        ...


def raise_if_cancelled(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise Cancelled
