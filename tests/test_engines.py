from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from helpers import png_bytes, spec, write_clip
from huggingface_hub.errors import HfHubHTTPError, InferenceTimeoutError

from wanreel import video
from wanreel.catalog import STORYBOARD, ModelSpec
from wanreel.config import Settings
from wanreel.engines import build_engines
from wanreel.engines.base import Cancelled, EngineError, RenderJob
from wanreel.engines.cloud import HuggingFaceEngine
from wanreel.engines.demo_space import DemoSpaceEngine, _default_client
from wanreel.engines.local import INSTALL_HINT, LocalWanEngine
from wanreel.engines.storyboard import StoryboardEngine


def job(tmp_path: Path, model: ModelSpec | None = None, **changes: Any) -> RenderJob:
    base = {
        "model": model or spec(),
        "prompt": "A paper boat",
        "width": 96,
        "height": 64,
        "frames": 9,
        "steps": 2,
        "seed": 5,
        "output": tmp_path / "out.mp4",
    }
    return RenderJob(**{**base, **changes})


def picture(tmp_path: Path) -> Path:
    path = tmp_path / "first.png"
    path.write_bytes(png_bytes())
    return path


def quiet(_fraction: float | None, _message: str) -> None:
    pass


def stopped() -> threading.Event:
    event = threading.Event()
    event.set()
    return event


def test_the_paid_token_is_kept_from_the_demo(settings: Settings) -> None:
    engines = build_engines(replace(settings, hf_token="paid"))
    assert engines["huggingface"].availability().ready
    assert "WANREEL_DEMO_TOKEN" in engines["demo"].availability().detail


def test_every_engine_is_offered_and_says_where_data_goes(settings: Settings) -> None:
    engines = build_engines(settings)
    assert list(engines) == ["local", "huggingface", "demo", "storyboard"]
    assert engines["local"].sends_data_to is None
    assert engines["huggingface"].sends_data_to
    assert engines["huggingface"].costs_money
    assert engines["demo"].sends_data_to


# Storyboard


@pytest.mark.parametrize("with_picture", [False, True])
def test_the_storyboard_draws_a_clip(tmp_path: Path, with_picture: bool) -> None:
    seen: list[float | None] = []
    image = picture(tmp_path) if with_picture else None
    task = job(tmp_path, STORYBOARD, image=image, label="Shot 1", prompt="A boat " * 100)
    StoryboardEngine().render(task, lambda value, _: seen.append(value), threading.Event())
    assert video.duration(task.output) == pytest.approx(9 / STORYBOARD.fps, abs=0.05)
    assert seen[-1] == 1


def test_the_storyboard_can_be_stopped(tmp_path: Path) -> None:
    with pytest.raises(Cancelled):
        StoryboardEngine().render(job(tmp_path, STORYBOARD), quiet, stopped())


# Free demo


class FakeCall:
    def __init__(self, result: Any, polls: int = 1) -> None:
        self._result = result
        self._polls = polls
        self.cancelled = False
        self.downloads = ""

    def done(self) -> bool:
        self._polls -= 1
        return self._polls < 0

    def status(self) -> Any:
        return SimpleNamespace(rank=3)

    def result(self) -> Any:
        if isinstance(self._result, Exception):
            raise self._result
        return self._result(self.downloads) if callable(self._result) else self._result

    def cancel(self) -> None:
        self.cancelled = True


def sends(content: bytes | None = None, wrapped: bool = False) -> Callable[[str], Any]:
    """Behave like gradio_client: put the clip in the download folder and answer with its path."""

    def answer(downloads: str) -> Any:
        clip = Path(downloads) / "clip.mp4"
        clip.write_bytes(content) if content is not None else write_clip(clip)
        return ({"video": str(clip)} if wrapped else str(clip), 5)

    return answer


class FakeSpace:
    def __init__(self, *calls: FakeCall) -> None:
        self.call = calls[-1]
        self._calls = list(calls)
        self.submitted = 0
        self.inputs: dict[str, Any] = {}

    def __call__(self, _space: str, _token: str | None, downloads: str) -> FakeSpace:
        for call in self._calls:
            call.downloads = downloads
        return self

    def submit(self, **inputs: Any) -> FakeCall:
        self.inputs = inputs
        self.submitted += 1
        return self._calls.pop(0) if len(self._calls) > 1 else self.call


@pytest.fixture(autouse=True)
def _fast_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("wanreel.engines.demo_space.POLL_SECONDS", 0.01)


@pytest.mark.parametrize("wrapped", [False, True])
def test_the_demo_saves_the_clip_it_gets(tmp_path: Path, wrapped: bool) -> None:
    space = FakeSpace(FakeCall(sends(wrapped=wrapped)))
    messages: list[str] = []
    task = job(tmp_path)
    DemoSpaceEngine(client_factory=space).render(
        task, lambda _, text: messages.append(text), threading.Event()
    )
    assert video.duration(task.output) > 1
    assert space.inputs["api_name"] == "/text_to_video"
    assert space.inputs["seed_ui"] == 5
    assert "In line, 3 ahead of you" in messages


def test_the_demo_uses_its_picture_mode_for_a_first_frame(tmp_path: Path) -> None:
    space = FakeSpace(FakeCall(sends()))
    task = job(tmp_path, image=picture(tmp_path))
    DemoSpaceEngine(client_factory=space).render(task, quiet, threading.Event())
    assert space.inputs["api_name"] == "/image_to_video"
    assert space.inputs["input_image_filepath"]["path"] == str(task.image)


def test_the_demo_gets_back_in_line_when_no_gpu_is_free(tmp_path: Path) -> None:
    busy = FakeCall(RuntimeError("No GPU was available after 60s."))
    space = FakeSpace(busy, FakeCall(sends()))
    task = job(tmp_path)
    DemoSpaceEngine(client_factory=space).render(task, quiet, threading.Event())
    assert task.output.exists()
    assert space.submitted == 2


def test_other_demo_errors_are_not_repeated(tmp_path: Path) -> None:
    space = FakeSpace(FakeCall(RuntimeError("You have exceeded your GPU quota")))
    with pytest.raises(EngineError):
        DemoSpaceEngine(client_factory=space).render(job(tmp_path), quiet, threading.Event())
    assert space.submitted == 1


def test_stopping_the_demo_cancels_the_remote_job(tmp_path: Path) -> None:
    space = FakeSpace(FakeCall(None, polls=100))
    with pytest.raises(Cancelled):
        DemoSpaceEngine(client_factory=space).render(job(tmp_path), quiet, stopped())
    assert space.call.cancelled


def test_the_demo_gives_up_after_a_while(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("wanreel.engines.demo_space.TIMEOUT_SECONDS", -1)
    space = FakeSpace(FakeCall(None, polls=100))
    with pytest.raises(EngineError, match="took too long"):
        DemoSpaceEngine(client_factory=space).render(job(tmp_path), quiet, threading.Event())


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (RuntimeError("You have exceeded your GPU quota"), "used up for today"),
        (RuntimeError("No GPU was available after 60s. <a href=x>"), "no GPU free right now"),
        (RuntimeError("server error at /home/secret"), "could not make this shot"),
        ((None, 5), "without sending a video"),
    ],
)
def test_demo_failures_are_explained(tmp_path: Path, result: Any, expected: str) -> None:
    engine = DemoSpaceEngine(client_factory=FakeSpace(FakeCall(result)))
    with pytest.raises(EngineError, match=expected) as caught:
        engine.render(job(tmp_path), quiet, threading.Event())
    assert "secret" not in str(caught.value)


def test_a_demo_answer_that_is_not_a_video_is_refused(tmp_path: Path) -> None:
    engine = DemoSpaceEngine(client_factory=FakeSpace(FakeCall(sends(b"<html>"))))
    with pytest.raises(EngineError, match="not a video"):
        engine.render(job(tmp_path), quiet, threading.Event())
    assert not (tmp_path / "out.mp4").exists()


@pytest.mark.parametrize("where", ["private.mp4", "\\\\server\\share\\clip.mp4"])
def test_the_demo_cannot_name_files_outside_its_downloads(tmp_path: Path, where: str) -> None:
    write_clip(tmp_path / "private.mp4")
    named = str(tmp_path / where) if where == "private.mp4" else where
    engine = DemoSpaceEngine(client_factory=FakeSpace(FakeCall((named, 5))))
    with pytest.raises(EngineError, match="without sending a video"):
        engine.render(job(tmp_path), quiet, threading.Event())
    assert not (tmp_path / "out.mp4").exists()


@pytest.mark.parametrize(("token", "sent"), [(None, False), ("mine", "mine")])
def test_a_saved_hugging_face_sign_in_is_never_sent_to_the_demo(
    monkeypatch: pytest.MonkeyPatch, token: str | None, sent: object
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr("gradio_client.Client", lambda _space, **options: seen.update(options))
    _default_client("space", token, "folder")
    assert seen["token"] == sent


# Hugging Face cloud


class FakeInference:
    def __init__(self, answer: bytes | Exception) -> None:
        self._answer = answer
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, _token: str, _provider: str) -> FakeInference:
        return self

    def _reply(self, kind: str, inputs: dict[str, Any]) -> bytes:
        self.calls.append((kind, inputs))
        if isinstance(self._answer, Exception):
            raise self._answer
        return self._answer

    def text_to_video(self, prompt: str, **inputs: Any) -> bytes:
        return self._reply("text", {"prompt": prompt, **inputs})

    def image_to_video(self, image: bytes, **inputs: Any) -> bytes:
        return self._reply("image", {"image": image, **inputs})


def http_error(status: int) -> HfHubHTTPError:
    request = httpx.Request("POST", "https://example.test")
    return HfHubHTTPError("no", response=httpx.Response(status, request=request))


@pytest.mark.parametrize("kind", ["text", "image"])
def test_the_cloud_saves_the_clip_it_gets(tmp_path: Path, kind: str) -> None:
    client = FakeInference(write_clip(tmp_path / "remote.mp4").read_bytes())
    task = job(tmp_path, image=picture(tmp_path) if kind == "image" else None)
    HuggingFaceEngine("token", client_factory=client).render(task, quiet, threading.Event())
    assert video.duration(task.output) > 1
    used, inputs = client.calls[0]
    assert used == kind
    assert inputs["num_frames"] == 9
    assert inputs["seed"] == 5


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (http_error(401), "did not accept your token"),
        (http_error(402), "out of credits"),
        (http_error(418), "error 418"),
        (InferenceTimeoutError("slow"), "took too long"),
        (ConnectionError("offline"), "Could not reach a provider"),
        (ValueError("no provider"), "Could not reach a provider"),
        (b"<html>", "not a video"),
    ],
)
def test_cloud_failures_are_explained(tmp_path: Path, answer: Any, expected: str) -> None:
    engine = HuggingFaceEngine("token", client_factory=FakeInference(answer))
    with pytest.raises(EngineError, match=expected):
        engine.render(job(tmp_path), quiet, threading.Event())


def test_the_cloud_is_never_called_without_a_token(tmp_path: Path) -> None:
    client = FakeInference(b"")
    engine = HuggingFaceEngine(None, client_factory=client)
    assert not engine.availability().ready
    with pytest.raises(EngineError, match="HF_TOKEN"):
        engine.render(job(tmp_path), quiet, threading.Event())
    assert client.calls == []


# This computer


def test_the_local_engine_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: None)
    assert LocalWanEngine().availability().detail == INSTALL_HINT
