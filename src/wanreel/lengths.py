"""Film lengths: reading what a person typed, and making shots add up to it."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from itertools import groupby

from .catalog import ModelSpec
from .models import MAX_FILM_SECONDS, MAX_SHOTS, MIN_SHOT_SECONDS, ShotDraft

CLOCK = re.compile(r"(?:(\d+):)?(\d+):(\d{1,2})")
UNITS = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?")
PLAIN = re.compile(r"()()(\d+(?:\.\d+)?)")
# Lengths are shared out in whole tenths of a second, so they add up exactly.
TENTHS = 10


class LengthError(ValueError):
    """A length that cannot be made, with a message for the person."""


def parse_length(text: str) -> float:
    """Read 90, 90s, 2m, 1h30m or 1:30 as seconds."""
    compact = text.strip().lower().replace(" ", "")
    match = next(filter(None, (p.fullmatch(compact) for p in (CLOCK, PLAIN, UNITS))), None)
    if not compact or match is None:
        raise LengthError("Write the length like 90s, 2m, 1h30m or 1:30.")
    hours, minutes, seconds = (float(part or 0) for part in match.groups())
    total = hours * 3600 + minutes * 60 + seconds
    if not MIN_SHOT_SECONDS <= total <= MAX_FILM_SECONDS:
        raise LengthError(f"A film can last from 1 second to {MAX_FILM_SECONDS / 3600:g} hours.")
    return total


def fit(shots: Sequence[ShotDraft], total: float, model: ModelSpec) -> tuple[ShotDraft, ...]:
    """Change shot lengths, keeping their proportions, so that they add up to `total`.

    When every shot is already as long as one render allows, a model that can chain gets
    longer shots. One that cannot gets each shot repeated as further takes.
    """
    if len(shots) * MIN_SHOT_SECONDS > total:
        # Repeats that filled a longer film are the first thing to go.
        shots = [next(same) for _, same in groupby(shots, lambda s: (s.title, s.prompt))]
    if len(shots) * MIN_SHOT_SECONDS > total:
        raise LengthError(f"{len(shots)} shots need at least {len(shots)} seconds.")
    longest = model.planned_seconds
    if len(shots) * longest < total:
        if model.from_image:
            longest = total
        else:
            copies = math.ceil(total / (len(shots) * longest))
            shots = [shot for shot in shots for _ in range(copies)]
    if len(shots) > MAX_SHOTS:
        raise LengthError(f"A film can have {MAX_SHOTS} shots. Choose a shorter length.")
    tenths = _share([shot.seconds for shot in shots], total, longest)
    return tuple(
        shot.model_copy(
            update={
                "seconds": part / TENTHS,
                "continues_previous": shot.continues_previous and model.from_image,
            }
        )
        for shot, part in zip(shots, tenths, strict=True)
    )


def _share(lengths: Sequence[float], total: float, longest: float) -> list[int]:
    """Scale lengths to `total`, holding each between the shortest and longest allowed."""

    def scaled(factor: float) -> list[float]:
        return [min(longest, max(MIN_SHOT_SECONDS, length * factor)) for length in lengths]

    low, high = 0.0, total / min(lengths)
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if sum(scaled(middle)) < total else (low, middle)
    most = math.floor(longest * TENTHS + 1e-6)
    parts = [min(most, math.floor(length * TENTHS + 1e-6)) for length in scaled(high)]
    spare = round(total * TENTHS) - sum(parts)
    while spare > 0 and any(part < most for part in parts):
        for index, part in enumerate(parts):
            if spare > 0 and part < most:
                parts[index] += 1
                spare -= 1
    return parts
