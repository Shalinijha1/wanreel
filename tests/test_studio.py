from __future__ import annotations

import pytest
from helpers import END, FakeEngine, close_to, film_request, png_bytes, spec, wait_for

from wanreel import video
from wanreel.engines.base import Availability, EngineError
from wanreel.models import ACTIVE, Film, ShotDraft, Status
from wanreel.store import FilmStore
from wanreel.studio import CANNOT_SAVE, UNEXPECTED, NotFound, Studio, StudioError


def finished(film: Film) -> bool:
    return film.status not in ACTIVE


def rendered(studio: Studio, *prompts: str, **changes: object) -> Film:
    return wait_for(studio, studio.create(film_request(*prompts, **changes)).id, finished)


def test_shots_become_one_film(studio: Studio, store: FilmStore) -> None:
    film = rendered(studio, "A boat", "The sea")
    assert film.status is Status.DONE
    assert [shot.status for shot in film.shots] == [Status.DONE] * 2
    output = store.media(film.id, film.video)
    assert video.duration(output) == pytest.approx(2, abs=0.01)
    assert all(store.media(film.id, shot.poster) for shot in film.shots)


def test_a_chained_shot_starts_on_the_last_frame_before_it(
    studio: Studio, engine: FakeEngine
) -> None:
    rendered(studio, "A boat", "It sails on", chained=(1,))
    assert engine.first_frames[0] is None
    assert close_to(engine.first_frames[1], END, 20)


def test_the_picture_is_used_for_the_first_shot_only(
    studio: Studio, engine: FakeEngine, store: FilmStore
) -> None:
    rendered(studio, "A boat", "The sea", image=store.add_upload(png_bytes("teal")))
    assert close_to(engine.first_frames[0], (0, 128, 128))
    assert engine.first_frames[1] is None


def test_an_image_only_model_uses_the_picture_for_every_cut(store: FilmStore) -> None:
    engine = FakeEngine(spec(from_text=False))
    studio = Studio({"fake": engine}, store)
    studio.start()
    try:
        rendered(studio, "A boat", "The sea", image=store.add_upload(png_bytes("teal")))
    finally:
        studio.stop()
    assert all(close_to(colour, (0, 128, 128)) for colour in engine.first_frames)


def test_a_seed_makes_a_film_repeatable(studio: Studio, engine: FakeEngine) -> None:
    rendered(studio, "A boat", "The sea", seed=7)
    assert [job.seed for job in engine.jobs] == [7, 8]


def test_a_failure_stops_the_film_and_keeps_what_worked(studio: Studio, engine: FakeEngine) -> None:
    engine.failures[2] = EngineError("The card ran out of memory.")
    film = rendered(studio, "One", "Two", "Three")
    assert film.status is Status.FAILED
    assert [s.status for s in film.shots] == [Status.DONE, Status.FAILED, Status.CANCELLED]
    assert film.shots[1].error == "The card ran out of memory."
    assert "Shot 2" in film.message
    assert len(engine.jobs) == 2


def test_resume_renders_only_what_is_missing(studio: Studio, engine: FakeEngine) -> None:
    engine.failures[2] = EngineError("Busy")
    failed = rendered(studio, "One", "Two", "Three")
    studio.resume(failed.id)
    film = wait_for(studio, failed.id, finished)
    assert film.status is Status.DONE
    assert [job.prompt for job in engine.jobs] == ["One", "Two", "Two", "Three"]
    assert film.shots[1].error is None


def test_unexpected_errors_stay_out_of_the_message(studio: Studio, engine: FakeEngine) -> None:
    engine.failures[1] = RuntimeError("secret path C:/Users/someone")
    film = rendered(studio, "One")
    assert film.shots[0].error == UNEXPECTED
    assert "secret" not in film.model_dump_json()


def test_the_queue_keeps_going_after_a_failure(studio: Studio, engine: FakeEngine) -> None:
    engine.failures[1] = RuntimeError("boom")
    assert rendered(studio, "One").status is Status.FAILED
    assert rendered(studio, "Two").status is Status.DONE


def test_a_retake_renders_the_chain_again_and_gives_the_film_a_new_name(
    studio: Studio, engine: FakeEngine
) -> None:
    film = rendered(studio, "One", "Two", "Three", chained=(1,))
    studio.retake(film.id, 0, ShotDraft(prompt="One, but at night", seconds=1))
    again = wait_for(studio, film.id, finished)
    assert [job.prompt for job in engine.jobs[3:]] == ["One, but at night", "Two"]
    assert [shot.take for shot in again.shots] == [2, 2, 1]
    assert again.video != film.video
    assert again.shots[0].clip != film.shots[0].clip


def test_a_failed_retake_keeps_the_earlier_take(studio: Studio, engine: FakeEngine) -> None:
    film = rendered(studio, "One")
    engine.failures[2] = EngineError("Busy")
    studio.retake(film.id, 0)
    again = wait_for(studio, film.id, finished)
    assert again.status is Status.FAILED
    assert again.shots[0].clip == film.shots[0].clip


def test_stopping_a_film_that_is_rendering(studio: Studio, engine: FakeEngine) -> None:
    engine.gate.clear()
    film = studio.create(film_request("One", "Two"))
    assert engine.started.wait(10)
    studio.cancel(film.id)
    stopped = wait_for(studio, film.id, finished)
    assert stopped.status is Status.CANCELLED
    assert all(shot.status is Status.CANCELLED for shot in stopped.shots)


def test_stopping_a_film_that_is_still_waiting(studio: Studio, engine: FakeEngine) -> None:
    engine.gate.clear()
    first = studio.create(film_request("One"))
    assert engine.started.wait(10)
    second = studio.create(film_request("Two"))
    assert studio.cancel(second.id).status is Status.CANCELLED
    engine.gate.set()
    assert wait_for(studio, first.id, finished).status is Status.DONE
    assert [job.prompt for job in engine.jobs] == ["One"]


def test_a_stopped_film_that_starts_again_is_rendered_once(
    studio: Studio, engine: FakeEngine
) -> None:
    engine.gate.clear()
    studio.create(film_request("One"))
    assert engine.started.wait(10)
    second = studio.create(film_request("Two"))
    studio.cancel(second.id)
    studio.resume(second.id)
    last = studio.create(film_request("Three"))
    engine.gate.set()
    assert wait_for(studio, last.id, finished).status is Status.DONE
    assert studio.film(second.id).status is Status.DONE
    assert [job.prompt for job in engine.jobs] == ["One", "Two", "Three"]


def test_a_full_disk_does_not_stop_later_films(
    studio: Studio, engine: FakeEngine, store: FilmStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.gate.clear()
    film = studio.create(film_request("One"))
    assert engine.started.wait(10)

    def full(_film: Film) -> None:
        raise OSError("No space left on device")

    with monkeypatch.context() as broken:
        broken.setattr(store, "save", full)
        engine.gate.set()
        failed = wait_for(studio, film.id, finished)
    assert failed.status is Status.FAILED
    assert failed.message == CANNOT_SAVE
    assert rendered(studio, "Two").status is Status.DONE


def test_an_old_cut_is_not_offered_when_joining_fails(
    studio: Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = rendered(studio, "One")

    def broken(*_args: object) -> None:
        raise video.VideoError("Could not join.")

    monkeypatch.setattr(video, "join", broken)
    studio.retake(film.id, 0)
    again = wait_for(studio, film.id, finished)
    assert again.status is Status.FAILED
    assert again.video is None


def test_portrait_is_refused_where_it_cannot_be_made(store: FilmStore) -> None:
    studio = Studio({"fake": FakeEngine(spec(portrait=False))}, store)
    with pytest.raises(StudioError, match="only makes landscape"):
        studio.create(film_request("One", shape="portrait"))


def test_a_rendering_film_cannot_be_changed_or_deleted(studio: Studio, engine: FakeEngine) -> None:
    engine.gate.clear()
    film = studio.create(film_request("One"))
    for action in (studio.delete, studio.resume, lambda i: studio.retake(i, 0)):
        with pytest.raises(StudioError, match="still rendering"):
            action(film.id)


def test_deleting_a_film_removes_its_files(studio: Studio, store: FilmStore) -> None:
    film = rendered(studio, "One")
    studio.delete(film.id)
    assert not store.folder(film.id).exists()
    assert store.load_all() == ()
    with pytest.raises(NotFound):
        studio.film(film.id)


def test_a_picture_is_removed_with_the_last_film_that_uses_it(
    studio: Studio, store: FilmStore
) -> None:
    image = store.add_upload(png_bytes())
    first, second = (rendered(studio, "One", image=image) for _ in range(2))
    studio.delete(first.id)
    assert store.upload(image) is not None
    studio.delete(second.id)
    assert store.upload(image) is None


def test_the_command_line_leaves_films_of_an_open_app_alone(
    store: FilmStore, engine: FakeEngine
) -> None:
    film = Studio({"fake": engine}, store).create(film_request("One"))
    other = Studio({"fake": engine}, store)
    other.start(recover=False)
    other.stop()
    assert store.load_all()[0].id == film.id
    assert store.load_all()[0].status is Status.QUEUED


def test_a_film_interrupted_by_closing_the_app_can_be_resumed(
    store: FilmStore, engine: FakeEngine
) -> None:
    closed = Studio({"fake": engine}, store)
    film = closed.create(film_request("One"))
    reopened = Studio({"fake": engine}, store)
    reopened.start()
    try:
        assert reopened.film(film.id).status is Status.CANCELLED
        reopened.resume(film.id)
        assert wait_for(reopened, film.id, finished).status is Status.DONE
    finally:
        reopened.stop()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"engine": "nope"}, "Choose where"),
        ({"model": "nope"}, "does not have that model"),
        ({"chained": (0,)}, "nothing to continue"),
        ({"image": "0" * 12}, "picture is missing"),
    ],
)
def test_requests_that_cannot_work_are_refused(
    studio: Studio, changes: dict[str, object], message: str
) -> None:
    with pytest.raises(StudioError, match=message):
        studio.create(film_request("One", **changes))
    assert studio.films() == ()


def test_text_only_models_refuse_pictures_and_chains(store: FilmStore) -> None:
    studio = Studio({"fake": FakeEngine(spec(from_image=False))}, store)
    with pytest.raises(StudioError, match="cannot chain"):
        studio.create(film_request("One", "Two", chained=(1,)))
    with pytest.raises(StudioError, match="cannot start from a picture"):
        studio.create(film_request("One", image=store.add_upload(png_bytes())))


def test_image_only_models_need_a_picture(store: FilmStore) -> None:
    studio = Studio({"fake": FakeEngine(spec(from_text=False))}, store)
    with pytest.raises(StudioError, match="needs a first-frame picture"):
        studio.create(film_request("One"))


def test_an_engine_that_is_not_set_up_explains_itself(studio: Studio, engine: FakeEngine) -> None:
    engine.state = Availability(False, "Set HF_TOKEN first.")
    with pytest.raises(StudioError, match="Set HF_TOKEN first"):
        studio.create(film_request("One"))


def test_retakes_are_checked(studio: Studio) -> None:
    film = rendered(studio, "One", "Two")
    with pytest.raises(NotFound):
        studio.retake(film.id, 5)
    with pytest.raises(StudioError, match="nothing to continue"):
        studio.retake(film.id, 0, ShotDraft(prompt="One", continues_previous=True))
