"""A storyboard, not AI: moving cards that let you check order and timing on any computer."""

from __future__ import annotations

import colorsys
import hashlib
import textwrap
import threading
from collections.abc import Iterator

from PIL import Image, ImageDraw, ImageFont

from .. import video
from ..catalog import STORYBOARD
from .base import Availability, Progress, RenderJob, raise_if_cancelled

ZOOM = 0.12
MAX_CARD_LINES = 3


def _shot_colour(prompt: str) -> tuple[int, int, int]:
    hue = hashlib.sha256(prompt.encode()).digest()[0] / 255
    red, green, blue = colorsys.hls_to_rgb(hue, 0.32, 0.35)
    return round(red * 255), round(green * 255), round(blue * 255)


def _lighter(colour: tuple[int, int, int]) -> tuple[int, ...]:
    return tuple(min(255, channel + 18) for channel in colour)


def _backdrop(job: RenderJob) -> Image.Image:
    """A picture slightly larger than the frame, so the camera has room to move."""
    size = (round(job.width * (1 + ZOOM)), round(job.height * (1 + ZOOM)))
    if job.image is not None:
        with Image.open(job.image) as source:
            return source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    colour = _shot_colour(job.prompt)
    backdrop = Image.new("RGB", size, colour)
    draw = ImageDraw.Draw(backdrop)
    spacing = size[1] // 6
    for offset in range(-size[1], size[0], spacing):
        draw.line([(offset, size[1]), (offset + size[1], 0)], fill=_lighter(colour), width=2)
    return backdrop


def _draw_card(frame: Image.Image, job: RenderJob, seconds: float) -> None:
    draw = ImageDraw.Draw(frame)
    margin = job.height // 16
    body = ImageFont.load_default(size=max(14, job.height // 22))
    small = ImageFont.load_default(size=max(12, job.height // 28))
    columns = max(20, round((job.width - 4 * margin) / (body.size * 0.52)))
    lines = textwrap.wrap(job.prompt, columns, max_lines=MAX_CARD_LINES, placeholder=" ...")
    line_height = round(body.size * 1.35)
    top = job.height - margin * 2 - line_height * len(lines)
    draw.rectangle([(0, top - margin), (job.width, job.height)], fill="black")
    for index, line in enumerate(lines):
        draw.text((margin * 2, top + index * line_height), line, font=body, fill="white")
    header = f"{job.label}   {seconds:04.1f} / {job.seconds:04.1f} s   Storyboard, not AI video"
    draw.rectangle([(0, 0), (job.width, margin * 2)], fill="black")
    draw.text((margin * 2, margin // 2), header, font=small, fill="white")


class StoryboardEngine:
    id = "storyboard"
    label = "Storyboard"
    summary = "Checks the order and timing of your shots. Runs on any computer, no AI pictures."
    sends_data_to = None
    costs_money = False
    models = (STORYBOARD,)

    def availability(self) -> Availability:
        return Availability(True, "Ready on this computer")

    def render(self, job: RenderJob, progress: Progress, cancel: threading.Event) -> None:
        video.write_frames(
            self._frames(job, progress, cancel), job.output, (job.width, job.height), job.model.fps
        )

    def _frames(
        self, job: RenderJob, progress: Progress, cancel: threading.Event
    ) -> Iterator[Image.Image]:
        backdrop = _backdrop(job)
        room_x, room_y = backdrop.width - job.width, backdrop.height - job.height
        for index in range(job.frames):
            raise_if_cancelled(cancel)
            travel = index / max(1, job.frames - 1)
            left, top = round(room_x * travel), round(room_y * travel)
            frame = backdrop.crop((left, top, left + job.width, top + job.height))
            _draw_card(frame, job, index / job.model.fps)
            progress((index + 1) / job.frames, "Drawing cards")
            yield frame
