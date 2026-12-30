"""The queue: renders one shot at a time and joins finished shots into a film."""

from __future__ import annotations

import logging
import math
import queue
import random
import tempfile
import threading
from collections.abc import Callable, Mapping
from itertools import accumulate
from pathlib import Path

from . import parts, video
from .catalog import ModelSpec
from .engines.base import Cancelled, Engine, EngineError, RenderJob, raise_if_cancelled
from .models import ACTIVE, MAX_SEED, Film, FilmRequest, Shape, Shot, ShotDraft, Status
from .store import FilmStore

log = logging.getLogger(__name__)

UNEXPECTED = "Something went wrong while rendering. The server log has the details."
CANNOT_SAVE = "The film could not be saved. Check for free disk space, then try again."


class StudioError(Exception):
    """A request that cannot be carried out, with a message for the person."""


class NotFound(StudioError):
    pass


class Studio:
    def __init__(self, engines: Mapping[str, Engine], store: FilmStore) -> None:
        self._engines = engines
        self._store = store
        self._lock = threading.RLock()
        self._queue: queue.Queue[tuple[str, tuple[int, ...], threading.Event] | None] = (
            queue.Queue()
        )
        self._cancels: dict[str, threading.Event] = {}
        self._films = {film.id: film for film in store.load_all()}
        self._worker = threading.Thread(target=self._work, name="wanreel-studio", daemon=True)

    # Lifecycle

    def start(self, recover: bool = True) -> None:
        """Begin rendering. Pass recover=False when another WanReel may own unfinished films."""
        if recover:
            with self._lock:
                self._films = {key: self._recover(film) for key, film in self._films.items()}
        self._worker.start()

    def stop(self) -> None:
        with self._lock:
            for event in self._cancels.values():
                event.set()
        self._queue.put(None)
        self._worker.join(timeout=10)

    def _recover(self, film: Film) -> Film:
        """A film that was rendering when the app closed can be continued by hand."""
        if film.status not in ACTIVE:
            return film
        shots = tuple(_stopped(shot, "Interrupted") for shot in film.shots)
        changes = {"shots": shots, "status": Status.CANCELLED, "message": "Interrupted"}
        recovered = film.model_copy(update=changes)
        self._store.save(recovered)
        return recovered

    # Reading

    def films(self) -> tuple[Film, ...]:
        with self._lock:
            return tuple(sorted(self._films.values(), key=lambda f: f.created_at, reverse=True))

    def film(self, film_id: str) -> Film:
        with self._lock:
            film = self._films.get(film_id)
        if film is None:
            raise NotFound("That film does not exist.")
        return film

    # Requests

    def create(self, request: FilmRequest) -> Film:
        _, model = self._resolve(request.engine, request.model)
        self._check_shots(request, model)
        first_seed = request.seed if request.seed is not None else random.randint(0, MAX_SEED)
        shots = tuple(
            Shot(**draft.model_dump(), seed=(first_seed + index) % (MAX_SEED + 1))
            for index, draft in enumerate(request.shots)
        )
        film = Film(**request.model_dump(exclude={"shots", "seed"}), shots=shots)
        self._enqueue(film, tuple(range(len(shots))))
        return self.film(film.id)

    def retake(self, film_id: str, index: int, draft: ShotDraft | None = None) -> Film:
        """Render a shot again, along with the shots chained to it."""
        with self._lock:
            film = self._idle(film_id)
            if not 0 <= index < len(film.shots):
                raise NotFound("That shot does not exist.")
            _, model = self._resolve(film.engine, film.model)
            if draft is not None:
                if index == 0 and draft.continues_previous:
                    raise StudioError("The first shot has nothing to continue from.")
                if draft.continues_previous and not model.from_image:
                    raise StudioError(f"{model.label} cannot chain shots.")
                _check_length(draft, model)
                film = film.with_shot(index, **draft.model_dump())
            previous = film.shots[index - 1]
            if film.shots[index].continues_previous and previous.status is not Status.DONE:
                raise StudioError("Render the previous shot first. This one continues from it.")
            film = film.with_shot(index, seed=random.randint(0, MAX_SEED))
            self._enqueue(film, film.chain_from(index))
        return self.film(film_id)

    def resume(self, film_id: str) -> Film:
        """Render whatever is still missing."""
        with self._lock:
            film = self._idle(film_id)
            self._resolve(film.engine, film.model)
            missing = [i for i, shot in enumerate(film.shots) if shot.status is not Status.DONE]
            # The same take, so that parts already rendered for a long shot are used.
            self._enqueue(film, tuple(missing), new_take=False)
        return self.film(film_id)

    def cancel(self, film_id: str) -> Film:
        with self._lock:
            film = self.film(film_id)
            if film.status in ACTIVE:
                self._cancels[film_id].set()
                if film.status is Status.QUEUED:
                    self._finish_stopped(film, Status.CANCELLED, "Stopped")
                else:
                    self._put(film.model_copy(update={"message": "Stopping"}))
        return self.film(film_id)

    def delete(self, film_id: str) -> None:
        with self._lock:
            self._idle(film_id)
            try:
                self._store.delete(film_id)
            except OSError as error:
                log.warning("Could not delete film %s: %s", film_id, error)
                raise StudioError("A file is in use. Close the video and try again.") from error
            image = self._films.pop(film_id).image
            if image and all(film.image != image for film in self._films.values()):
                self._store.delete_upload(image)

    def _idle(self, film_id: str) -> Film:
        film = self.film(film_id)
        if film.status in ACTIVE:
            raise StudioError("This film is still rendering. Stop it first.")
        return film

    def _resolve(self, engine_id: str, model_id: str) -> tuple[Engine, ModelSpec]:
        engine = self._engines.get(engine_id)
        if engine is None:
            raise StudioError("Choose where to render from the list.")
        model = next((m for m in engine.models if m.id == model_id), None)
        if model is None:
            raise StudioError(f"{engine.label} does not have that model.")
        state = engine.availability()
        if not state.ready:
            raise StudioError(state.detail)
        return engine, model

    def _check_shots(self, request: FilmRequest, model: ModelSpec) -> None:
        if request.shots[0].continues_previous:
            raise StudioError("The first shot has nothing to continue from.")
        if not model.from_image:
            if any(shot.continues_previous for shot in request.shots):
                raise StudioError(f"{model.label} cannot chain shots.")
            if request.image:
                raise StudioError(f"{model.label} cannot start from a picture.")
        for shot in request.shots:
            _check_length(shot, model)
        if request.shape is Shape.PORTRAIT and not model.portrait:
            raise StudioError(f"{model.label} only makes landscape video through this route.")
        if not model.from_text and not request.image:
            raise StudioError(f"{model.label} needs a first-frame picture.")
        if request.image and self._store.upload(request.image) is None:
            raise StudioError("The first-frame picture is missing. Add it again.")

    # State changes

    def _put(self, film: Film, save: bool = True) -> None:
        with self._lock:
            if save:
                self._store.save(film)
            self._films[film.id] = film

    def _change(self, film_id: str, change: Callable[[Film], Film], save: bool = True) -> Film:
        with self._lock:
            film = change(self._films[film_id])
            self._put(film, save)
            return film

    def _enqueue(self, film: Film, indexes: tuple[int, ...], new_take: bool = True) -> None:
        chosen = frozenset(indexes)
        waiting = {"status": Status.QUEUED, "progress": 0.0, "message": "Waiting", "error": None}
        shots = tuple(
            shot.model_copy(update={**waiting, "take": shot.take + new_take})
            if index in chosen
            else shot
            for index, shot in enumerate(film.shots)
        )
        queued = {"shots": shots, "status": Status.QUEUED, "message": "Waiting"}
        cancel = threading.Event()
        with self._lock:
            self._put(film.model_copy(update=queued))
            self._cancels[film.id] = cancel
            self._queue.put((film.id, indexes, cancel))

    def _finish_stopped(self, film: Film, status: Status, message: str) -> None:
        shots = tuple(_stopped(shot, "Not rendered") for shot in film.shots)
        self._put(film.model_copy(update={"shots": shots, "status": status, "message": message}))

    # The worker thread

    def _work(self) -> None:
        while (item := self._queue.get()) is not None:
            film_id, indexes, cancel = item
            try:
                with self._lock:
                    # Each request has its own cancel event, so a stopped request stays
                    # stopped even after the same film is started again.
                    if cancel.is_set() or film_id not in self._films:
                        continue
                    rendering = {"status": Status.RENDERING}
                    self._put(self._films[film_id].model_copy(update=rendering))
                self._render_film(film_id, indexes, cancel)
            except Exception:
                # Most likely a full disk. Keep the thread alive for the next film.
                log.exception("Could not record the state of film %s", film_id)
                self._give_up(film_id)

    def _give_up(self, film_id: str) -> None:
        """Mark a film as failed in memory when even saving it does not work."""
        with self._lock:
            film = self._films.get(film_id)
            if film is not None and film.status in ACTIVE:
                shots = tuple(_stopped(shot, "Not rendered") for shot in film.shots)
                failed = {"shots": shots, "status": Status.FAILED, "message": CANNOT_SAVE}
                self._put(film.model_copy(update=failed), save=False)

    def _render_film(self, film_id: str, indexes: tuple[int, ...], cancel: threading.Event) -> None:
        current = indexes[0] if indexes else 0
        try:
            for current in indexes:
                self._render_shot(film_id, current, cancel)
            joining = {"message": "Joining the shots", "video": None}
            self._change(film_id, lambda f: f.model_copy(update=joining))
            self._join(film_id, cancel)
        except Cancelled:
            self._finish_stopped(self.film(film_id), Status.CANCELLED, "Stopped")
        except (EngineError, video.VideoError) as error:
            self._fail(film_id, current, str(error))
        except Exception:
            log.exception("Film %s failed on shot %d", film_id, current + 1)
            self._fail(film_id, current, UNEXPECTED)

    def _fail(self, film_id: str, index: int, reason: str) -> None:
        film = self.film(film_id)
        if film.shots[index].status in ACTIVE:
            failed = {"status": Status.FAILED, "message": "Failed", "error": reason}
            film = film.with_shot(index, **failed)
            reason = f"Shot {index + 1} failed: {reason}"
        self._finish_stopped(film, Status.FAILED, reason)

    def _render_shot(self, film_id: str, index: int, cancel: threading.Event) -> None:
        raise_if_cancelled(cancel)
        film = self._change(
            film_id,
            lambda f: f.with_shot(index, status=Status.RENDERING, message="Starting").model_copy(
                update={"message": f"Rendering shot {index + 1} of {len(f.shots)}"}
            ),
            save=False,  # after a crash, a waiting shot and a started one are treated the same
        )
        shot = film.shots[index]
        engine, model = self._resolve(film.engine, film.model)
        folder = self._store.folder(film_id)
        clip = folder / f"shot-{index + 1}-take-{shot.take}.mp4"
        width, height = model.size(film.shape, film.quality)
        # One frame more for a chained shot, because joining drops its first one.
        needed = math.ceil(shot.seconds * model.fps - 1e-6) + int(shot.continues_previous)

        def progress(fraction: float | None, message: str) -> None:
            self._change(
                film_id,
                lambda f: f.with_shot(index, progress=fraction, message=message),
                save=False,
            )

        with tempfile.TemporaryDirectory() as scratch:
            job = RenderJob(
                model=model,
                prompt=shot.prompt,
                width=width,
                height=height,
                frames=needed,
                steps=model.steps(film.quality),
                seed=shot.seed,
                output=clip,
                image=self._first_frame(film, index, model, (width, height), Path(scratch)),
                label=f"Shot {index + 1}" + (f": {shot.title}" if shot.title else ""),
            )
            parts.render(engine, job, needed, progress, cancel)
        poster = video.poster(clip, clip.with_suffix(".jpg"))
        done = {"status": Status.DONE, "progress": 1.0, "message": "Done", "error": None}
        self._change(
            film_id, lambda f: f.with_shot(index, clip=clip.name, poster=poster.name, **done)
        )
        parts.discard(folder, index + 1)

    def _first_frame(
        self, film: Film, index: int, model: ModelSpec, size: tuple[int, int], scratch: Path
    ) -> Path | None:
        source: Path | None = None
        if film.shots[index].continues_previous:
            previous = film.shots[index - 1].clip
            if previous is None:
                raise EngineError("The previous shot is missing, so this one cannot continue it.")
            source = video.last_frame(
                self._store.folder(film.id) / previous, scratch / "previous.png"
            )
        elif film.image and (index == 0 or not model.from_text):
            source = self._store.upload(film.image)
            if source is None:
                raise EngineError("The first-frame picture is missing.")
        return video.fit_image(source, scratch / "first.png", size) if source else None

    def _join(self, film_id: str, cancel: threading.Event) -> None:
        film = self.film(film_id)
        if any(shot.clip is None or shot.status is not Status.DONE for shot in film.shots):
            self._finish_stopped(film, Status.CANCELLED, "Some shots are not rendered yet")
            return
        folder = self._store.folder(film_id)
        _, model = self._resolve(film.engine, film.model)
        # A new name per version, so browsers never show an old cut from their cache.
        output = folder / f"film-{sum(shot.take for shot in film.shots)}.mp4"
        clips = [
            video.Clip(folder / str(shot.clip), shot.continues_previous, frames)
            for shot, frames in zip(film.shots, _frame_counts(film, model.fps), strict=True)
        ]

        def before_clip(index: int) -> None:
            raise_if_cancelled(cancel)
            joining = {"message": f"Joining shot {index + 1} of {len(clips)}"}
            self._change(film_id, lambda f: f.model_copy(update=joining), save=False)

        video.join(clips, output, model.size(film.shape, film.quality), model.fps, before_clip)
        raise_if_cancelled(cancel)
        done = {"status": Status.DONE, "message": "Done", "video": output.name}
        self._change(film_id, lambda f: f.model_copy(update=done))


def _frame_counts(film: Film, fps: int) -> list[int]:
    """Frames per shot. Rounding the running total keeps even a long film to its length."""
    ends = [math.floor(end * fps + 0.5) for end in accumulate(s.seconds for s in film.shots)]
    return [end - start for start, end in zip([0, *ends], ends, strict=False)]


def _check_length(shot: ShotDraft, model: ModelSpec) -> None:
    if not model.from_image and shot.seconds > model.max_seconds:
        raise StudioError(
            f"{model.label} makes shots of up to {model.max_seconds:g} seconds. "
            "Use more shots for a longer film."
        )


def _stopped(shot: Shot, message: str) -> Shot:
    if shot.status not in ACTIVE:
        return shot
    return shot.model_copy(update={"status": Status.CANCELLED, "progress": 0.0, "message": message})
