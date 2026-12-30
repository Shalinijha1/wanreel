"""Claude as the film's director: plans shots, revises them, and reviews finished takes."""

from __future__ import annotations

import base64
import logging
import math
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel, Field, ValidationError

from . import video
from .catalog import ModelSpec
from .lengths import fit
from .models import MAX_PROMPT_CHARS, MAX_SHOT_SECONDS, MIN_SHOT_SECONDS, Shape, Shot, ShotDraft
from .prompts import OUTLINE_SYSTEM, PLAN_SYSTEM, REVIEW_SYSTEM

log = logging.getLogger(__name__)

MAX_TOKENS = 16_000
REVIEW_FRAMES = 4
TITLE_CHARS = 80
# How much film one reply plans, and how many shots one reply rewrites. Longer replies
# would be cut off.
SECONDS_PER_REPLY = 60
SHORTEST_SCENE_SECONDS = 10
SHOTS_PER_REPLY = 15
SHOTS_LOOKED_BACK = 3
FALLBACK_BETA = "server-side-fallback-2026-07-01"
SETUP_HINT = (
    'Sign in with the command "ant auth login", or set ANTHROPIC_API_KEY, then restart. '
    "You can still write the shots yourself."
)
INCOMPLETE = "Claude's answer was incomplete. Try again."
STATUS_MESSAGES = {
    401: "Claude did not accept your credentials. " + SETUP_HINT,
    403: "Your Claude account cannot use this model.",
    429: "Claude is limiting requests. Wait a minute and retry.",
    529: "Claude is busy right now. Wait a minute and retry.",
}

Reply = TypeVar("Reply", bound=BaseModel)


class PlannedShot(BaseModel):
    title: str = Field(description="Two to five words naming the shot")
    prompt: str = Field(description="The complete prompt for the video model")
    seconds: float = Field(description="Length of the shot in seconds")
    continues_previous: bool


class FilmPlan(BaseModel):
    title: str = Field(description="A short title for the film")
    approach: str = Field(
        description="One or two plain sentences telling the person how you staged their idea"
    )
    shots: list[PlannedShot]


class Scene(BaseModel):
    summary: str = Field(description="Two to four sentences: what happens and what is seen")
    seconds: float = Field(description="Length of the scene in seconds")


class Outline(BaseModel):
    title: str = Field(description="A short title for the film")
    approach: str = Field(
        description="One or two plain sentences telling the person how you staged their idea"
    )
    look: str = Field(description="Full descriptions of recurring characters, places and style")
    scenes: list[Scene]


class Review(BaseModel):
    keep: bool = Field(description="True when the take is good enough to use")
    verdict: str = Field(description="One or two plain sentences on how the take turned out")
    problems: list[str] = Field(description="Specific visible problems; empty when there are none")
    better_prompt: str | None = Field(description="Replacement prompt, or null to keep the take")


class Plan(BaseModel):
    """A film plan after its limits have been enforced."""

    title: str
    approach: str
    shots: tuple[ShotDraft, ...]


class DirectorError(Exception):
    """Claude could not help, with a message for the person."""


def _image_block(path: Path) -> dict[str, Any]:
    kind = "image/png" if path.suffix == ".png" else "image/jpeg"
    data = base64.standard_b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": kind, "data": data}}


@dataclass(frozen=True)
class Brief:
    """What the person asked for."""

    idea: str
    model: ModelSpec
    shape: Shape
    image: Path | None = None


def _usable(
    planned: Sequence[PlannedShot], model: ModelSpec, opening: bool, longest: float
) -> list[ShotDraft]:
    """JSON schemas sent to Claude cannot carry number ranges, so apply them here."""
    drafts = [
        ShotDraft(
            title=shot.title[:TITLE_CHARS],
            prompt=shot.prompt.strip()[:MAX_PROMPT_CHARS],
            seconds=round(min(max(shot.seconds, MIN_SHOT_SECONDS), longest), 1),
            continues_previous=shot.continues_previous and model.from_image,
        )
        for shot in planned
        if shot.prompt.strip()
    ]
    if not drafts:
        raise DirectorError("Claude did not plan any shots. Add more detail to your idea.")
    if opening:
        drafts[0] = drafts[0].model_copy(update={"continues_previous": False})
    return drafts


def _fill(shots: Sequence[ShotDraft], seconds: float, model: ModelSpec) -> tuple[ShotDraft, ...]:
    """Fit planned shots to a length, leaving out any there is no room for."""
    return fit(shots[: max(1, int(seconds / MIN_SHOT_SECONDS))], seconds, model)


def _portions(scenes: Sequence[Scene], total: float) -> list[tuple[int, str, float]]:
    """Scale the scenes to the film's length and split them into what one reply can plan."""
    kept = scenes[: max(1, int(total / SHORTEST_SCENE_SECONDS))]
    # A quarter of the average at least, so that no scene is squeezed to nothing.
    average = max(1.0, sum(max(0.0, scene.seconds) for scene in kept) / len(kept))
    weights = [max(average / 4, scene.seconds) for scene in kept]
    portions = []
    for index, weight in enumerate(weights):
        seconds = total * weight / sum(weights)
        pieces = math.ceil(seconds / SECONDS_PER_REPLY)
        for piece in range(pieces):
            where = f"part {piece + 1} of {pieces} of scene {index + 1}"
            portions.append((index, where, seconds / pieces))
    # Whole tenths that still add up, because that is what shot lengths are kept in.
    ends = [0.0]
    for _, _, seconds in portions:
        ends.append(ends[-1] + seconds)
    exact = [round(b, 1) - round(a, 1) for a, b in pairwise(ends)]
    return [(i, where, round(s, 1)) for (i, where, _), s in zip(portions, exact, strict=True)]


def _content(brief: Brief, parts: Sequence[str]) -> list[dict[str, Any]]:
    """The idea, what the video model can do, then whatever this request adds."""
    model = brief.model
    chaining = "can" if model.from_image else "cannot, so always leave continues_previous false"
    text = [
        f"<idea>\n{brief.idea}\n</idea>",
        f"Frame: {brief.shape.value}. Shot length: {MIN_SHOT_SECONDS:g} to "
        f"{model.planned_seconds:g} seconds. Chaining shots: {chaining}.",
    ]
    if brief.image is not None:
        text.append(
            "The attached picture is the exact first frame of shot 1. Describe how it comes "
            "to life, and match its subject and look in the later shots."
        )
    pictures = [_image_block(brief.image)] if brief.image is not None else []
    return [*pictures, {"type": "text", "text": "\n\n".join([*text, *parts])}]


class Director:
    def __init__(self, model: str, client_factory: Callable[[], Any] = anthropic.Anthropic) -> None:
        self._model = model
        self._client_factory = client_factory

    def ready(self) -> bool:
        """True when credentials were found. Does not contact Claude."""
        try:
            client = self._client_factory()
        except anthropic.AnthropicError as error:
            log.warning("Claude is not set up correctly: %s", error)
            return False
        return any((client.api_key, client.auth_token, client.credentials))

    def plan(
        self,
        idea: str,
        model: ModelSpec,
        shape: Shape,
        image: Path | None = None,
        current: tuple[ShotDraft, ...] = (),
        note: str = "",
        seconds: float | None = None,
    ) -> Iterator[Plan]:
        """Turn an idea into shots, or change the current shots to follow a note.

        A long film takes many requests, so this yields the whole plan so far after each one.
        The last plan is the finished one. `seconds` is the length the film should have.
        """
        brief = Brief(idea, model, shape, image)
        if current:
            yield from self._revise(brief, current, note, seconds)
        elif seconds is None or seconds <= SECONDS_PER_REPLY:
            yield self._plan_at_once(brief, seconds)
        else:
            yield from self._plan_by_scene(brief, seconds)

    def _plan_at_once(self, brief: Brief, seconds: float | None) -> Plan:
        length = [] if seconds is None else [f"Length to fill: {seconds:g} seconds."]
        plan = self._ask(PLAN_SYSTEM, _content(brief, length), FilmPlan)
        shots = tuple(_usable(plan.shots, brief.model, True, brief.model.planned_seconds))
        if seconds is not None:
            shots = _fill(shots, seconds, brief.model)
        return Plan(title=plan.title[:TITLE_CHARS], approach=plan.approach, shots=shots)

    def _plan_by_scene(self, brief: Brief, seconds: float) -> Iterator[Plan]:
        length = [f"Length of the whole film: {seconds:g} seconds."]
        outline = self._ask(OUTLINE_SYSTEM, _content(brief, length), Outline)
        if not outline.scenes:
            raise DirectorError("Claude did not plan any scenes. Add more detail to your idea.")
        plan = Plan(title=outline.title[:TITLE_CHARS], approach=outline.approach, shots=())
        yield plan
        for scene, where, share in _portions(outline.scenes, seconds):
            before = "\n".join(s.model_dump_json() for s in plan.shots[-SHOTS_LOOKED_BACK:])
            parts = [
                f"<outline>\n{outline.model_dump_json()}\n</outline>",
                f"<shots_just_before>\n{before or 'None. This is the opening.'}\n"
                "</shots_just_before>",
                f"Plan only {where}: {outline.scenes[scene].summary}",
                f"Length to fill: {share:g} seconds. Copy the descriptions in `look` word for word "
                "into every prompt they appear in.",
            ]
            first = not plan.shots
            opening = brief if first else Brief(brief.idea, brief.model, brief.shape)
            reply = self._ask(PLAN_SYSTEM, _content(opening, parts), FilmPlan)
            usable = _usable(reply.shots, brief.model, first, brief.model.planned_seconds)
            added = _fill(usable, share, brief.model)
            plan = plan.model_copy(update={"shots": (*plan.shots, *added)})
            yield plan

    def _revise(
        self, brief: Brief, current: tuple[ShotDraft, ...], note: str, seconds: float | None
    ) -> Iterator[Plan]:
        plan = Plan(title="", approach="", shots=())
        # Shots stretched to fill a length, or typed by hand, may be longer than Claude plans.
        longest = MAX_SHOT_SECONDS if brief.model.from_image else brief.model.max_seconds
        for start in range(0, len(current), SHOTS_PER_REPLY):
            group = current[start : start + SHOTS_PER_REPLY]
            shots = "\n".join(shot.model_dump_json() for shot in group)
            parts = [
                f"<current_shots>\n{shots}\n</current_shots>\n<note>\n{note}\n</note>",
                "Follow the note. Copy every shot it does not affect exactly as it is. Shots "
                "longer than the length given above are long on purpose, so keep their seconds.",
            ]
            if len(current) > SHOTS_PER_REPLY:
                parts.append(
                    f"These are shots {start + 1} to {start + len(group)} of {len(current)}. The "
                    "others are handled separately, so return only these, and change them only if "
                    "the note is about this part of the film."
                )
            opening = brief if start == 0 else Brief(brief.idea, brief.model, brief.shape)
            reply = self._ask(PLAN_SYSTEM, _content(opening, parts), FilmPlan)
            done = (*plan.shots, *_usable(reply.shots, brief.model, start == 0, longest))
            plan = Plan(
                title=plan.title or reply.title[:TITLE_CHARS],
                approach=plan.approach or reply.approach,
                shots=done,
            )
            rest = current[start + len(group) :]
            if rest:
                yield plan.model_copy(update={"shots": (*done, *rest)})
        if seconds is not None:
            plan = plan.model_copy(update={"shots": _fill(plan.shots, seconds, brief.model)})
        yield plan

    def review(self, shot: Shot, clip: Path) -> Review:
        """Look at a finished take and say whether it is worth another."""
        with tempfile.TemporaryDirectory() as scratch:
            stills = video.sample_frames(clip, Path(scratch), REVIEW_FRAMES)
            content = [_image_block(still) for still in stills]
        content.append({"type": "text", "text": f"<prompt>\n{shot.prompt}\n</prompt>"})
        review = self._ask(REVIEW_SYSTEM, content, Review)
        better = None if review.keep else (review.better_prompt or "")[:MAX_PROMPT_CHARS] or None
        return review.model_copy(update={"better_prompt": better})

    def _ask(self, system: str, content: list[dict[str, Any]], reply: type[Reply]) -> Reply:
        if not self.ready():
            raise DirectorError(SETUP_HINT)
        schema = {"type": "json_schema", "schema": anthropic.transform_schema(reply)}
        try:
            response = self._client_factory().beta.messages.create(
                model=self._model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": content}],
                output_config={"effort": "medium", "format": schema},
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.APIError as error:
            raise DirectorError(_explain(error)) from error
        # Look at why Claude stopped before reading the answer: a declined or cut-off
        # reply can hold half a plan.
        if response.stop_reason == "refusal":
            raise DirectorError("Claude declined this request. Change the idea and try again.")
        if response.stop_reason != "end_turn":
            log.warning("Unusable reply from Claude: %s", response.stop_reason)
            raise DirectorError(INCOMPLETE)
        text = "".join(block.text for block in response.content if block.type == "text")
        try:
            return reply.model_validate_json(text)
        except ValidationError as error:
            log.warning("Claude's reply did not match the schema: %s", error)
            raise DirectorError(INCOMPLETE) from error


def _explain(error: anthropic.APIError) -> str:
    if isinstance(error, anthropic.APIConnectionError):
        return "Could not reach Claude. Check your internet connection."
    if not isinstance(error, anthropic.APIStatusError):
        log.warning("Claude request failed: %s", error)
        return "Claude's answer could not be read. Try again."
    log.warning("Claude request %s failed: %s", error.request_id, error.message)
    if "credit balance" in error.message.lower():
        return "Your Claude account is out of API credits."
    return STATUS_MESSAGES.get(
        error.status_code, f"Claude returned an error ({error.status_code})."
    )
