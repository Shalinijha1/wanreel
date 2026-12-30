"""The director is tested through the real Anthropic SDK, with only the network replaced."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest
from helpers import png_bytes, spec, write_clip

from wanreel.director import Director, DirectorError, Plan
from wanreel.models import Shape, Shot, ShotDraft

SHOT = {"title": "Boat", "prompt": "A paper boat", "seconds": 4, "continues_previous": False}
PLAN = {"title": "Paper boat", "approach": "Two shots.", "shots": [SHOT]}


def message(body: object, stop_reason: str = "end_turn") -> httpx2.Response:
    text = body if isinstance(body, str) else json.dumps(body)
    return httpx2.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


def failure(status: int, text: str = "no") -> httpx2.Response:
    error = {"type": "error", "error": {"type": "api_error", "message": text}}
    return httpx2.Response(status, json=error)


class Claude:
    """Gives its prepared answers in order, repeating the last, and remembers the questions."""

    def __init__(self, *responses: httpx2.Response | Exception) -> None:
        self._responses = responses
        self.requests: list[httpx2.Request] = []

    def __call__(self) -> anthropic.Anthropic:
        transport = httpx2.MockTransport(self._answer)
        return anthropic.Anthropic(
            api_key="test", max_retries=0, http_client=httpx2.Client(transport=transport)
        )

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        response = self._responses[min(len(self.requests), len(self._responses)) - 1]
        if isinstance(response, Exception):
            raise response
        return response

    @property
    def body(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)

    @property
    def texts(self) -> list[str]:
        bodies = [json.loads(request.content) for request in self.requests]
        return [body["messages"][0]["content"][-1]["text"] for body in bodies]

    @property
    def text(self) -> str:
        return self.texts[-1]


def last_plan(director: Director, *args: Any, **options: Any) -> Plan:
    return list(director.plan(*args, **options))[-1]


def plan_with(shots: list[dict[str, Any]], **model: object) -> tuple[ShotDraft, ...]:
    claude = Claude(message({**PLAN, "shots": shots}))
    return last_plan(Director("m", claude), "A boat", spec(**model), Shape.LANDSCAPE).shots


def test_an_idea_becomes_shots() -> None:
    claude = Claude(message(PLAN))
    plan = last_plan(Director("claude-opus-5-6", claude), "A boat", spec(), Shape.PORTRAIT)
    assert plan.title == "Paper boat"
    assert plan.shots[0].prompt == "A paper boat"
    assert claude.body["model"] == "claude-opus-5-6"
    assert claude.body["fallbacks"] == "default"
    assert claude.body["output_config"]["effort"] == "medium"
    assert claude.body["output_config"]["format"]["type"] == "json_schema"
    assert "server-side-fallback" in claude.requests[0].headers["anthropic-beta"]
    assert "A boat" in claude.text
    assert "portrait" in claude.text


def test_claude_sees_the_first_frame(tmp_path: Path) -> None:
    picture = tmp_path / "first.png"
    picture.write_bytes(png_bytes())
    claude = Claude(message(PLAN))
    last_plan(Director("m", claude), "A boat", spec(), Shape.LANDSCAPE, picture)
    image = claude.body["messages"][0]["content"][0]
    assert image["type"] == "image"
    assert image["source"]["media_type"] == "image/png"
    assert "exact first frame" in claude.text


def test_a_note_is_sent_with_the_current_shots() -> None:
    claude = Claude(message(PLAN))
    current = (ShotDraft(prompt="A red boat"),)
    last_plan(
        Director("m", claude), "A boat", spec(), Shape.LANDSCAPE, None, current, "Make it blue"
    )
    assert "A red boat" in claude.text
    assert "Make it blue" in claude.text


def test_plans_are_kept_inside_the_model_limits() -> None:
    shots = plan_with([{**SHOT, "seconds": 60}, {**SHOT, "seconds": 0}], max_seconds=5)
    assert [shot.seconds for shot in shots] == [5, 1]
    assert len(plan_with([SHOT] * 20)) == 20


def outline(*seconds: float) -> httpx2.Response:
    scenes = [{"summary": f"Scene {n}", "seconds": s} for n, s in enumerate(seconds, 1)]
    return message({"title": "Voyage", "approach": "Slowly.", "look": "RED BOAT", "scenes": scenes})


def test_a_length_is_filled_exactly() -> None:
    claude = Claude(message({**PLAN, "shots": [SHOT, SHOT]}))
    plan = last_plan(Director("m", claude), "A boat", spec(), Shape.LANDSCAPE, seconds=9)
    assert "Length to fill: 9 seconds" in claude.text
    assert sum(shot.seconds for shot in plan.shots) == pytest.approx(9)


def test_a_long_film_is_outlined_and_then_planned_by_scene(tmp_path: Path) -> None:
    picture = tmp_path / "first.png"
    picture.write_bytes(png_bytes())
    chained = {**SHOT, "continues_previous": True}
    claude = Claude(outline(60, 120), message({**PLAN, "shots": [chained] * 15}))
    plans = list(
        Director("m", claude).plan("A boat", spec(), Shape.LANDSCAPE, picture, seconds=200)
    )
    # The outline, two replies for the first scene and three for the second.
    assert [len(plan.shots) for plan in plans] == [0, 15, 30, 45, 60, 75]
    assert plans[-1].title == "Voyage"
    assert sum(shot.seconds for shot in plans[-1].shots) == pytest.approx(200)
    assert not plans[-1].shots[0].continues_previous
    assert plans[-1].shots[15].continues_previous
    assert "This is the opening" in claude.texts[1]
    assert all("RED BOAT" in text for text in claude.texts[1:])
    assert "Scene 2" in claude.texts[-1].split("Plan only")[1]
    pictures = [b"base64" in request.content for request in claude.requests]
    assert pictures == [True, True, False, False, False, False]


def test_planning_that_fails_halfway_has_given_the_shots_so_far() -> None:
    claude = Claude(outline(60, 60), message({**PLAN, "shots": [SHOT] * 12}), failure(429))
    plans = Director("m", claude).plan("A boat", spec(), Shape.LANDSCAPE, seconds=120)
    assert [len(next(plans).shots) for _ in range(2)] == [0, 12]
    with pytest.raises(DirectorError, match="limiting"):
        next(plans)


def test_badly_sized_scenes_still_fill_the_length() -> None:
    claude = Claude(outline(0, 9000, -5, 1), message({**PLAN, "shots": [SHOT] * 30}))
    plan = last_plan(Director("m", claude), "A boat", spec(), Shape.LANDSCAPE, seconds=61)
    assert sum(shot.seconds for shot in plan.shots) == pytest.approx(61)
    with pytest.raises(DirectorError, match="did not plan any scenes"):
        last_plan(Director("m", Claude(outline())), "A boat", spec(), Shape.LANDSCAPE, seconds=61)


def test_a_note_on_a_long_plan_is_worked_through_in_groups() -> None:
    current = tuple(ShotDraft(prompt=f"Old {n}") for n in range(20))
    claude = Claude(message({**PLAN, "shots": [SHOT] * 15}), message({**PLAN, "shots": [SHOT] * 5}))
    plans = list(Director("m", claude).plan("A boat", spec(), Shape.LANDSCAPE, None, current, "Go"))
    assert [len(plan.shots) for plan in plans] == [20, 20]
    assert plans[0].shots[15].prompt == "Old 15"
    assert "shots 16 to 20 of 20" in claude.texts[1]
    assert "Old 14" not in claude.texts[1]


def test_a_note_keeps_shots_that_are_long_on_purpose() -> None:
    current = (ShotDraft(prompt="A boat", seconds=120),)
    claude = Claude(message({**PLAN, "shots": [{**SHOT, "seconds": 120}]}))
    director = Director("m", claude)
    plan = last_plan(director, "A boat", spec(), Shape.LANDSCAPE, None, current, "Night")
    assert plan.shots[0].seconds == 120


def test_plans_never_chain_what_cannot_be_chained() -> None:
    chained = {**SHOT, "continues_previous": True}
    assert [s.continues_previous for s in plan_with([chained, chained])] == [False, True]
    assert not any(s.continues_previous for s in plan_with([chained, chained], from_image=False))


def test_blank_shots_are_dropped() -> None:
    assert len(plan_with([{**SHOT, "prompt": "  "}, SHOT])) == 1
    with pytest.raises(DirectorError, match="did not plan any shots"):
        plan_with([{**SHOT, "prompt": " "}])


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (failure(401), "did not accept your credentials"),
        (failure(403), "cannot use this model"),
        (failure(429), "limiting requests"),
        (failure(400, "Your credit balance is too low"), "out of API credits"),
        (failure(500), "error \\(500\\)"),
        (httpx2.ConnectError("offline"), "Could not reach Claude"),
        (message("", "refusal"), "declined"),
        (message('{"title": "Pap', "refusal"), "declined"),
        (message('{"title": "Pap', "max_tokens"), "incomplete"),
        (message(PLAN, "max_tokens"), "incomplete"),
        (message("not json"), "incomplete"),
        (message({"title": "x"}), "incomplete"),
    ],
)
def test_every_failure_has_a_readable_message(response: Any, expected: str) -> None:
    with pytest.raises(DirectorError, match=expected):
        last_plan(Director("m", Claude(response)), "A boat", spec(), Shape.LANDSCAPE)


def test_without_credentials_claude_is_not_called() -> None:
    director = Director("m")
    assert not director.ready()
    with pytest.raises(DirectorError, match="ANTHROPIC_API_KEY"):
        last_plan(director, "A boat", spec(), Shape.LANDSCAPE)


def test_a_broken_sign_in_counts_as_not_ready() -> None:
    def broken() -> Any:
        raise anthropic.AnthropicError("bad profile")

    assert not Director("m", broken).ready()


@pytest.fixture
def review(tmp_path: Path) -> Callable[[dict[str, Any]], Any]:
    clip = write_clip(tmp_path / "clip.mp4", frames=17)

    def run(answer: dict[str, Any]) -> Any:
        claude = Claude(message(answer))
        result = Director("m", claude).review(Shot(prompt="A paper boat"), clip)
        kinds = [block["type"] for block in claude.body["messages"][0]["content"]]
        assert kinds == ["image"] * 4 + ["text"]
        assert "A paper boat" in claude.text
        return result

    return run


def test_a_weak_take_comes_back_with_a_better_prompt(review: Callable[..., Any]) -> None:
    answer = {"keep": False, "verdict": "v", "problems": ["No boat"], "better_prompt": "A boat"}
    result = review(answer)
    assert not result.keep
    assert result.better_prompt == "A boat"


def test_a_good_take_never_suggests_a_retake(review: Callable[..., Any]) -> None:
    answer = {"keep": True, "verdict": "v", "problems": [], "better_prompt": "Something else"}
    assert review(answer).better_prompt is None
