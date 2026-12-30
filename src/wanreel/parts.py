"""Shots longer than one render: made in parts, each starting where the last one ended."""

from __future__ import annotations

import logging
import math
import os
import tempfile
import threading
from dataclasses import replace
from pathlib import Path

from . import video
from .engines.base import Engine, Progress, RenderJob, raise_if_cancelled
from .models import MAX_SEED

log = logging.getLogger(__name__)

PART = "-part-"
UNFINISHED = "unfinished.mp4"
# Not worth another render. Joining holds the last frame for the moment that is missing.
SHORTFALL_SECONDS = 0.25


def render(
    engine: Engine, job: RenderJob, needed: int, progress: Progress, cancel: threading.Event
) -> None:
    """Write about `needed` frames to `job.output`, in as many parts as that takes.

    Finished parts stay on disk until the whole shot is done, so a shot that stops or fails
    goes on from its last good part instead of paying for everything again.
    """
    if job.output.exists():
        return  # finished earlier, but the app stopped before that was recorded
    model = job.model
    parts: list[video.Clip] = []
    have = 0
    while have < needed - model.fps * SHORTFALL_SECONDS:
        if parts and not model.from_image:
            log.warning("%s made %d of %d frames", model.label, have, needed)
            break
        raise_if_cancelled(cancel)
        number, overlap = len(parts) + 1, 1 if parts else 0
        # Share what is left evenly, so the last part is never a sliver.
        still_to_make = math.ceil((needed - have) / (model.most_frames - overlap))
        frames = model.frames(math.ceil((needed - have) / still_to_make) + overlap)
        count = number - 1 + still_to_make
        path = job.output.with_name(f"{job.output.stem}{PART}{number}.mp4")
        if not path.exists():
            label = job.label if count == 1 else f"{job.label} (part {number} of {count})"
            seed = (job.seed + number - 1) % (MAX_SEED + 1)
            part = replace(job, frames=frames, seed=seed, label=label, output=path)
            report = _part_progress(progress, number, count, have / needed, frames / needed)
            _render_part(engine, part, parts[-1].path if parts else None, report, cancel)
        got = video.count_frames(path, model.fps) - overlap
        if got < min(frames - overlap, needed - have) / 2:
            path.unlink()
            raise video.VideoError("The video came back much shorter than asked. Try again.")
        parts.append(video.Clip(path, continues_previous=bool(parts)))
        have += got
    _join_parts(job, parts, progress, cancel)


def discard(folder: Path, shot_number: int) -> None:
    """Remove parts left by any take of a shot."""
    for path in folder.glob(f"shot-{shot_number}-take-*{PART}*.mp4"):
        path.unlink(missing_ok=True)


def _part_progress(
    progress: Progress, number: int, count: int, start: float, share: float
) -> Progress:
    if count == 1:
        return progress

    def report(fraction: float | None, message: str) -> None:
        done = None if fraction is None else min(1.0, start + fraction * share)
        progress(done, f"Part {number} of {count}: {message}")

    return report


def _render_part(
    engine: Engine,
    job: RenderJob,
    previous: Path | None,
    progress: Progress,
    cancel: threading.Event,
) -> None:
    """Write under another name first: a part that exists is always a complete one."""
    unfinished = job.output.with_name(UNFINISHED)
    with tempfile.TemporaryDirectory() as scratch:
        image = job.image
        if previous is not None:
            last = video.last_frame(previous, Path(scratch) / "last.png")
            size = (job.width, job.height)
            image = video.fit_image(last, Path(scratch) / "first.png", size)
        engine.render(replace(job, image=image, output=unfinished), progress, cancel)
    os.replace(unfinished, job.output)


def _join_parts(
    job: RenderJob, parts: list[video.Clip], progress: Progress, cancel: threading.Event
) -> None:
    """Like a part, the finished shot only ever appears under its own name when complete."""
    if len(parts) == 1:
        os.replace(parts[0].path, job.output)
        return

    def before_clip(index: int) -> None:
        raise_if_cancelled(cancel)
        progress(1.0, f"Joining part {index + 1} of {len(parts)}")

    joined = job.output.with_name(UNFINISHED)
    video.join(parts, joined, (job.width, job.height), job.model.fps, before_clip)
    os.replace(joined, job.output)
