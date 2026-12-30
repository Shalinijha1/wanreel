"""Small stand-ins shared by the tests. Nothing here uses the network or a GPU."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

from PIL import Image

from wanreel import video
from wanreel.catalog import ModelSpec
from wanreel.engines.base import Availability, Progress, RenderJob, raise_if_cancelled
from wanreel.models import Film, FilmRequest, ShotDraft
from wanreel.studio import Studio

FPS = 8
SIZE = (96, 64)
WAIT_SECONDS = 30
START, END = (200, 30, 30), (30, 160, 60)


def spec(**changes: object) -> ModelSpec:
    base = {
        "id": "tiny",
        "label": "Tiny",
        "repo": "",
        "fps": FPS,
        "draft": SIZE,
        "final": SIZE,
        "draft_steps": 2,
        "final_steps": 4,
        "guidance": 1.0,
        "max_seconds": 5.0,
    }
    return ModelSpec(**{**base, **changes})


class FakeEngine:
    """Writes a clip that ends on another colour, and can be told to fail or to wait."""

    id = "fake"
    label = "Fake"
    summary = "For tests"
    sends_data_to = None
    costs_money = False

    def __init__(self, *models: ModelSpec) -> None:
        self.models = models or (spec(),)
        self.jobs: list[RenderJob] = []
        self.first_frames: list[tuple[int, int, int] | None] = []
        self.failures: dict[int, Exception] = {}
        self.gate = threading.Event()
        self.gate.set()
        self.started = threading.Event()
        self.state = Availability(True, "Ready")

    def availability(self) -> Availability:
        return self.state

    def render(self, job: RenderJob, progress: Progress, cancel: threading.Event) -> None:
        self.jobs.append(job)
        self.first_frames.append(middle_colour(job.image) if job.image else None)
        self.started.set()
        progress(0.5, "Halfway")
        while not self.gate.wait(0.01):
            raise_if_cancelled(cancel)
        if failure := self.failures.pop(len(self.jobs), None):
            raise failure
        size = (job.width, job.height)
        colours = [START] * (job.frames - 2) + [END] * 2
        video.write_frames((Image.new("RGB", size, c) for c in colours), job.output, size, FPS)


def write_clip(
    path: Path,
    colour: tuple[int, int, int] = (200, 30, 30),
    frames: int = 9,
    size: tuple[int, int] = SIZE,
) -> Path:
    video.write_frames((Image.new("RGB", size, colour) for _ in range(frames)), path, size, FPS)
    return path


def middle_colour(path: Path) -> tuple[int, int, int]:
    with Image.open(path) as image:
        return image.convert("RGB").getpixel((image.width // 2, image.height // 2))


def close_to(actual: tuple[int, int, int], wanted: tuple[int, int, int], slack: int = 12) -> bool:
    return all(abs(a - b) <= slack for a, b in zip(actual, wanted, strict=True))


def png_bytes(colour: str = "teal", size: tuple[int, int] = (120, 80)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, colour).save(buffer, "PNG")
    return buffer.getvalue()


def film_request(*prompts: str, chained: tuple[int, ...] = (), **changes: object) -> FilmRequest:
    shots = tuple(
        ShotDraft(prompt=prompt, seconds=1, continues_previous=index in chained)
        for index, prompt in enumerate(prompts)
    )
    return FilmRequest(**{"engine": "fake", "model": "tiny", "shots": shots, **changes})


def wait_for(studio: Studio, film_id: str, reached: Callable[[Film], bool]) -> Film:
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        film = studio.film(film_id)
        if reached(film):
            return film
        time.sleep(0.01)
    raise AssertionError(f"Timed out. Last state: {film.status}, {film.message}")
