"""Films of any length: the arithmetic, and shots longer than one render."""

from __future__ import annotations

import pytest
from helpers import END, FPS, FakeEngine, close_to, film_request, spec, wait_for, write_clip

from wanreel import video
from wanreel.catalog import STORYBOARD, WAN_1_3B, WAN_5B, ModelSpec
from wanreel.engines.base import EngineError, RenderJob
from wanreel.lengths import LengthError, fit, parse_length
from wanreel.models import ACTIVE, Film, ShotDraft, Status
from wanreel.store import FilmStore
from wanreel.studio import Studio, StudioError


def finished(film: Film) -> bool:
    return film.status not in ACTIVE


def shot(seconds: float = 4, prompt: str = "A boat") -> ShotDraft:
    return ShotDraft(prompt=prompt, seconds=seconds)


def film_frames(store: FilmStore, film: Film) -> int:
    assert film.video is not None, film.message
    return video.count_frames(store.folder(film.id) / film.video, FPS)


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("90", 90), ("90s", 90), ("2m", 120), ("1h30m", 5400), ("1:30", 90), ("1:00:05", 3605)],
)
def test_lengths_can_be_written_in_several_ways(text: str, seconds: float) -> None:
    assert parse_length(text) == seconds


@pytest.mark.parametrize("text", ["", "soon", "1h30", "0", "-5", "25h", "nan"])
def test_unclear_lengths_are_refused(text: str) -> None:
    with pytest.raises(LengthError):
        parse_length(text)


@pytest.mark.parametrize("model", [WAN_5B, WAN_1_3B, STORYBOARD])
@pytest.mark.parametrize("total", [3, 7.3, 60, 754.9, 7200])
def test_shots_add_up_to_the_film_length(model: ModelSpec, total: float) -> None:
    fitted = fit([shot(4), shot(2), shot(9)], total, model)
    assert sum(s.seconds for s in fitted) == pytest.approx(total, abs=0.001)
    assert min(s.seconds for s in fitted) >= 1
    if not model.from_image:
        assert max(s.seconds for s in fitted) <= model.max_seconds


def test_fitting_keeps_the_shots_in_proportion() -> None:
    assert [s.seconds for s in fit([shot(1), shot(2)], 6, WAN_5B)] == [2, 4]


def test_a_text_only_model_repeats_shots_in_order_instead_of_stretching_them() -> None:
    fitted = fit([shot(prompt="One"), shot(prompt="Two")], 20, WAN_1_3B)
    assert [s.prompt for s in fitted] == ["One", "One", "Two", "Two"]


def test_a_text_only_model_drops_the_links_between_shots() -> None:
    linked = shot().model_copy(update={"continues_previous": True})
    assert not any(s.continues_previous for s in fit([shot(), linked], 8, WAN_1_3B))
    assert fit([shot(), linked], 8, WAN_5B)[1].continues_previous


def test_too_many_shots_for_the_length_is_explained() -> None:
    with pytest.raises(LengthError, match="3 shots need at least 3 seconds"):
        fit([shot(prompt=str(number)) for number in range(3)], 2, WAN_5B)


def test_repeats_made_for_a_long_film_go_when_it_is_shortened() -> None:
    long = fit([shot(prompt="One"), shot(prompt="Two")], 3600, WAN_1_3B)
    assert [s.prompt for s in fit(long, 8, WAN_1_3B)] == ["One", "Two"]


def test_a_long_shot_is_made_in_parts_that_carry_on(
    studio: Studio, engine: FakeEngine, store: FilmStore
) -> None:
    film = studio.create(film_request("A boat", shots=(shot(12.5),)))
    film = wait_for(studio, film.id, finished)
    assert film.status is Status.DONE, film.message
    assert len(engine.jobs) == 3
    assert all(job.frames <= spec().most_frames for job in engine.jobs)
    assert engine.first_frames[0] is None
    assert all(close_to(colour, END, 20) for colour in engine.first_frames[1:])
    assert len({job.seed for job in engine.jobs}) == 3
    assert film_frames(store, film) == 100
    assert not list(store.folder(film.id).glob("*part*"))


def test_a_long_shot_goes_on_from_its_last_good_part(
    studio: Studio, engine: FakeEngine, store: FilmStore
) -> None:
    engine.failures[3] = EngineError("The daily limit is used up.")
    film = studio.create(film_request("A boat", shots=(shot(19),)))
    failed = wait_for(studio, film.id, finished)
    assert failed.status is Status.FAILED
    studio.resume(film.id)
    film = wait_for(studio, film.id, finished)
    assert film.status is Status.DONE, film.message
    # Four parts and one failure: the first two parts were not rendered again.
    assert len(engine.jobs) == 5
    assert film_frames(store, film) == 19 * FPS


def test_a_new_take_does_not_reuse_old_parts(
    studio: Studio, engine: FakeEngine, store: FilmStore
) -> None:
    engine.failures[2] = EngineError("Busy")
    film = studio.create(film_request("A boat", shots=(shot(9),)))
    wait_for(studio, film.id, finished)
    studio.retake(film.id, 0, shot(9, "A boat at night"))
    assert wait_for(studio, film.id, finished).status is Status.DONE
    assert [job.prompt for job in engine.jobs[2:]] == ["A boat at night"] * 2
    assert not list(store.folder(film.id).glob("*part*"))


def test_parts_that_come_back_far_too_short_stop_the_shot(
    studio: Studio, engine: FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def tiny(job: object, *_args: object) -> None:
        write_clip(job.output, frames=3)
        engine.jobs.append(job)

    monkeypatch.setattr(engine, "render", tiny)
    film = studio.create(film_request("A boat", shots=(shot(60),)))
    film = wait_for(studio, film.id, finished)
    assert "much shorter than asked" in film.message
    assert len(engine.jobs) == 1


def test_a_clip_that_comes_back_a_little_short_does_not_shorten_the_film(
    store: FilmStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = FakeEngine(spec(from_image=False))

    def short(job: RenderJob, *_args: object) -> None:
        engine.jobs.append(job)
        write_clip(job.output, frames=job.frames - 10)

    monkeypatch.setattr(engine, "render", short)
    studio = Studio({"fake": engine}, store)
    studio.start()
    try:
        film = studio.create(film_request("A boat", shots=(shot(5),)))
        film = wait_for(studio, film.id, finished)
    finally:
        studio.stop()
    assert len(engine.jobs) == 1
    assert film_frames(store, film) == 5 * FPS


def test_a_short_clip_is_carried_on_when_the_model_can(
    studio: Studio, engine: FakeEngine, store: FilmStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def short(job: RenderJob, *_args: object) -> None:
        engine.jobs.append(job)
        write_clip(job.output, frames=min(job.frames, 25))

    monkeypatch.setattr(engine, "render", short)
    film = studio.create(film_request("A boat", shots=(shot(5),)))
    film = wait_for(studio, film.id, finished)
    assert len(engine.jobs) == 2
    assert film_frames(store, film) == 5 * FPS


def test_a_finished_clip_is_not_paid_for_twice(
    studio: Studio, engine: FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full_disk(*_args: object) -> None:
        raise video.VideoError("No space left.")

    with monkeypatch.context() as broken:
        broken.setattr("wanreel.studio.video.poster", full_disk)
        film = studio.create(film_request("A boat", shots=(shot(9),)))
        assert wait_for(studio, film.id, finished).status is Status.FAILED
    studio.resume(film.id)
    assert wait_for(studio, film.id, finished).status is Status.DONE
    assert len(engine.jobs) == 2


def test_a_result_that_arrives_after_stop_is_used_later(
    studio: Studio, engine: FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def deaf(job: RenderJob, *_args: object) -> None:
        """Like a paid request, which cannot be called back."""
        engine.jobs.append(job)
        engine.started.set()
        engine.gate.wait(10)
        write_clip(job.output, frames=job.frames)

    monkeypatch.setattr(engine, "render", deaf)
    engine.gate.clear()
    film = studio.create(film_request("A boat", shots=(shot(9),)))
    assert engine.started.wait(10)
    studio.cancel(film.id)
    engine.gate.set()
    assert wait_for(studio, film.id, finished).status is Status.CANCELLED
    studio.resume(film.id)
    assert wait_for(studio, film.id, finished).status is Status.DONE
    assert len(engine.jobs) == 2


def test_a_shot_cannot_continue_from_an_outdated_one(studio: Studio, engine: FakeEngine) -> None:
    film = studio.create(film_request("A boat", "It sails on", chained=(1,)))
    wait_for(studio, film.id, finished)
    engine.failures[3] = EngineError("Busy")
    studio.retake(film.id, 0, shot(1, "A red boat"))
    wait_for(studio, film.id, finished)
    with pytest.raises(StudioError, match="previous shot first"):
        studio.retake(film.id, 1)


def test_a_text_only_model_refuses_a_shot_it_cannot_extend(store: FilmStore) -> None:
    studio = Studio({"fake": FakeEngine(spec(from_image=False))}, store)
    with pytest.raises(StudioError, match="up to 5 seconds"):
        studio.create(film_request("A boat", shots=(shot(6),)))


def test_a_film_of_many_shots_lasts_exactly_as_long_as_asked(
    studio: Studio, store: FilmStore
) -> None:
    # 1.3 seconds is 10.4 frames, so careless rounding would drift with every shot.
    shots = tuple(shot(1.3, f"Shot {number}") for number in range(10))
    film = studio.create(film_request("x", shots=shots))
    film = wait_for(studio, film.id, finished)
    assert film.status is Status.DONE, film.message
    assert film_frames(store, film) == 13 * FPS
