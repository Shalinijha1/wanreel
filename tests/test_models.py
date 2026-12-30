from __future__ import annotations

from pathlib import Path

import pytest
from helpers import film_request
from pydantic import ValidationError

from wanreel.catalog import LTX_FREE, WAN_1_3B, WAN_5B, WAN_14B_CLOUD, ModelSpec
from wanreel.config import DEFAULT_CLAUDE_MODEL, Settings
from wanreel.models import Film, Quality, Shape, Shot, ShotDraft


def film_of(*chained: bool) -> Film:
    shots = tuple(Shot(prompt="A boat", continues_previous=value) for value in chained)
    return Film(
        title="t",
        engine="e",
        model="m",
        shape=Shape.LANDSCAPE,
        quality=Quality.DRAFT,
        shots=shots,
    )


@pytest.mark.parametrize("prompt", ["", "   \n "])
def test_a_shot_needs_words(prompt: str) -> None:
    with pytest.raises(ValidationError):
        ShotDraft(prompt=prompt)


@pytest.mark.parametrize("seconds", [0, 0.5, 86_401, float("nan"), float("inf")])
def test_shot_length_is_limited(seconds: float) -> None:
    with pytest.raises(ValidationError):
        ShotDraft(prompt="A boat", seconds=seconds)


def test_a_film_can_have_hundreds_of_shots() -> None:
    assert len(film_request(*["A boat"] * 700).shots) == 700


def test_changing_a_shot_leaves_the_original_film_alone() -> None:
    film = film_of(False, False)
    changed = film.with_shot(1, message="Working")
    assert film.shots[1].message == "Waiting"
    assert changed.shots[1].message == "Working"
    assert changed.shots[0] is film.shots[0]


@pytest.mark.parametrize(
    ("chained", "start", "expected"),
    [
        ((False, True, True, False), 0, (0, 1, 2)),
        ((False, True, True, False), 1, (1, 2)),
        ((False, True, True, False), 3, (3,)),
        ((False, False), 0, (0,)),
    ],
)
def test_a_new_take_reaches_every_shot_chained_to_it(
    chained: tuple[bool, ...], start: int, expected: tuple[int, ...]
) -> None:
    assert film_of(*chained).chain_from(start) == expected


@pytest.mark.parametrize("wanted", [1, 24, 25, 60, 81])
@pytest.mark.parametrize("model", [WAN_5B, WAN_1_3B, WAN_14B_CLOUD])
def test_wan_frame_counts_follow_the_4n_plus_1_rule(model: ModelSpec, wanted: int) -> None:
    frames = model.frames(wanted)
    assert frames % 4 == 1
    assert wanted <= frames <= max(5, wanted + 3)


def test_five_seconds_matches_the_official_wan_settings() -> None:
    assert WAN_5B.most_frames == WAN_5B.frames(9999) == 121
    assert WAN_1_3B.most_frames == 81
    assert LTX_FREE.frames(60) % 8 == 1


def test_portrait_swaps_width_and_height() -> None:
    assert WAN_5B.size(Shape.LANDSCAPE, Quality.FINAL) == (1280, 704)
    assert WAN_5B.size(Shape.PORTRAIT, Quality.FINAL) == (704, 1280)
    assert WAN_5B.steps(Quality.FINAL) > WAN_5B.steps(Quality.DRAFT)


@pytest.mark.parametrize("quality", list(Quality))
def test_wan_5b_sizes_fit_its_32_pixel_grid(quality: Quality) -> None:
    assert all(side % 32 == 0 for side in WAN_5B.size(Shape.LANDSCAPE, quality))


def test_settings_have_safe_defaults() -> None:
    settings = Settings.from_env({})
    assert settings.claude_model == DEFAULT_CLAUDE_MODEL
    assert settings.hf_token is None
    assert settings.data_dir == Path.home() / "WanReel"
    assert "localhost" in settings.allowed_hosts


def test_settings_come_from_the_environment() -> None:
    settings = Settings.from_env(
        {"WANREEL_DATA": "films", "HF_TOKEN": "", "WANREEL_HOSTS": "reel.lan, ,studio.lan"}
    )
    assert settings.data_dir == Path("films")
    assert settings.hf_token is None
    assert settings.allowed_hosts[-2:] == ("reel.lan", "studio.lan")
