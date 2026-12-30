from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from helpers import FakeEngine, png_bytes, wait_for

from wanreel import __main__ as cli
from wanreel import video
from wanreel.app import create_app
from wanreel.config import Settings
from wanreel.director import DirectorError, Plan, Review
from wanreel.engines.base import EngineError
from wanreel.models import ACTIVE, ShotDraft

HEADERS = {"X-WanReel": "1"}
SHOT = {"prompt": "A paper boat", "seconds": 1}
FILM = {"engine": "fake", "model": "tiny", "shots": [SHOT]}


class FakeDirector:
    def __init__(self) -> None:
        self.asked: list[tuple[Any, ...]] = []
        self.error: str | None = None
        self.late_error: str | None = None

    def ready(self) -> bool:
        return True

    def plan(self, *args: Any, seconds: float | None = None) -> Iterator[Plan]:
        self.asked.append((*args, seconds))
        if self.error:
            raise DirectorError(self.error)
        yield Plan(title="Boat", approach="", shots=())
        if self.late_error:
            raise DirectorError(self.late_error)
        yield Plan(title="Boat", approach="One shot.", shots=(ShotDraft(prompt="A boat"),))

    def review(self, *args: Any) -> Review:
        self.asked.append(args)
        return Review(keep=True, verdict="Fine.", problems=[], better_prompt=None)


@pytest.fixture
def director() -> FakeDirector:
    return FakeDirector()


@pytest.fixture
def client(settings: Settings, engine: FakeEngine, director: FakeDirector) -> Iterator[TestClient]:
    app = create_app(settings, {"fake": engine}, director)
    with TestClient(app, base_url="http://localhost", headers=HEADERS) as client:
        yield client
        engine.gate.set()


def finished_film(client: TestClient) -> dict[str, Any]:
    made = client.post("/api/films", json=FILM)
    assert made.status_code == 201
    studio = client.app.state.studio
    wait_for(studio, made.json()["id"], lambda film: film.status not in ACTIVE)
    return client.get(f"/api/films/{made.json()['id']}").json()


def test_the_page_and_its_files_load(client: TestClient) -> None:
    page = client.get("/")
    assert "WanReel" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for name in ("app.js", "api.js", "style.css", "icon.svg"):
        assert client.get(f"/{name}").status_code == 200


def test_status_describes_every_engine(client: TestClient) -> None:
    status = client.get("/api/status").json()
    assert status["director"]["ready"]
    assert status["engines"][0]["models"][0]["id"] == "tiny"


def test_a_film_goes_from_request_to_download(client: TestClient) -> None:
    film = finished_film(client)
    assert film["status"] == "done"
    assert client.get("/api/films").json()[0]["id"] == film["id"]
    clip = client.get(f"/media/{film['id']}/{film['video']}", headers={"Range": "bytes=0-9"})
    assert clip.status_code == 206
    assert clip.headers["content-type"] == "video/mp4"


def test_retake_review_and_delete(client: TestClient, director: FakeDirector) -> None:
    film = finished_film(client)
    base = f"/api/films/{film['id']}"
    assert client.post(f"{base}/shots/1/review").json()["keep"]
    assert director.asked[0][0].prompt == "A paper boat"
    retake = client.post(f"{base}/shots/1/retake", json={**SHOT, "prompt": "At night"})
    assert retake.json()["shots"][0]["take"] == 2
    wait_for(client.app.state.studio, film["id"], lambda f: f.status not in ACTIVE)
    assert client.post(f"{base}/resume").status_code == 200
    wait_for(client.app.state.studio, film["id"], lambda f: f.status not in ACTIVE)
    assert client.delete(base).status_code == 204
    assert client.get(base).status_code == 404


def test_claude_does_not_judge_an_old_take_by_new_words(
    client: TestClient, engine: FakeEngine, director: FakeDirector
) -> None:
    film = finished_film(client)
    base = f"/api/films/{film['id']}"
    engine.failures[2] = EngineError("Busy")
    client.post(f"{base}/shots/1/retake", json={**SHOT, "prompt": "At night"})
    wait_for(client.app.state.studio, film["id"], lambda f: f.status not in ACTIVE)
    assert client.post(f"{base}/shots/1/review").status_code == 409
    assert director.asked == []


def test_no_page_loads_scripts_from_another_website(client: TestClient) -> None:
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404


def test_a_film_can_be_stopped(client: TestClient, engine: FakeEngine) -> None:
    engine.gate.clear()
    film = client.post("/api/films", json=FILM).json()
    assert client.post(f"/api/films/{film['id']}/cancel").status_code == 200
    stopped = wait_for(client.app.state.studio, film["id"], lambda f: f.status not in ACTIVE)
    assert stopped.status == "cancelled"
    assert client.delete(f"/api/films/{film['id']}").status_code == 204


def test_planning_passes_the_picture_to_claude(client: TestClient, director: FakeDirector) -> None:
    upload = client.post("/api/uploads", files={"file": ("a.png", png_bytes(), "image/png")})
    assert upload.status_code == 201
    request = {"idea": "A boat", "engine": "fake", "model": "tiny", "image": upload.json()["id"]}
    lines = client.post("/api/plan", json=request).text.splitlines()
    assert [len(json.loads(line)["shots"]) for line in lines] == [0, 1]
    assert director.asked[0][3].is_file()


def test_planning_that_fails_halfway_ends_with_the_reason(
    client: TestClient, director: FakeDirector
) -> None:
    director.late_error = "Claude is busy."
    request = {"idea": "A boat", "engine": "fake", "model": "tiny", "seconds": 600}
    lines = client.post("/api/plan", json=request).text.splitlines()
    assert json.loads(lines[-1]) == {"error": "Claude is busy."}
    assert director.asked[0][-2] == 600


def test_shots_can_be_fitted_to_a_length(client: TestClient) -> None:
    shots = [SHOT, {**SHOT, "prompt": "The sea"}]
    request = {"engine": "fake", "model": "tiny", "seconds": 30, "shots": shots}
    fitted = client.post("/api/fit", json=request).json()
    assert [shot["seconds"] for shot in fitted] == [15, 15]
    too_short = client.post("/api/fit", json={**request, "seconds": 1})
    assert (too_short.status_code, "at least 2" in too_short.json()["detail"]) == (409, True)


def test_problems_come_back_as_readable_messages(
    client: TestClient, director: FakeDirector
) -> None:
    plan = {"idea": "A boat", "engine": "fake", "model": "tiny"}
    director.error = "Claude is limiting requests."
    answer = client.post("/api/plan", json=plan)
    assert (answer.status_code, answer.json()["detail"]) == (502, director.error)
    assert client.post("/api/plan", json={**plan, "model": "x"}).status_code == 409
    assert client.post("/api/plan", json={**plan, "image": "0" * 12}).status_code == 409
    assert client.post("/api/films", json={**FILM, "shots": []}).status_code == 422
    assert client.post("/api/films/000000000000/shots/1/review").status_code == 404
    bad = client.post("/api/uploads", files={"file": ("a.png", b"nope", "image/png")})
    assert bad.status_code == 415


def test_oversized_uploads_are_refused(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("wanreel.app.MAX_UPLOAD_BYTES", 10)
    files = {"file": ("a.png", png_bytes(), "image/png")}
    assert client.post("/api/uploads", files=files).status_code == 413


def test_other_websites_cannot_drive_the_app(client: TestClient, engine: FakeEngine) -> None:
    del client.headers["X-WanReel"]
    assert client.post("/api/films", json=FILM).status_code == 403
    assert engine.jobs == []


def test_unknown_hosts_are_refused(client: TestClient) -> None:
    assert client.get("/api/films", headers={"Host": "evil.example"}).status_code == 400


@pytest.mark.parametrize("name", ["film.json", "..%2Ffilm.json", "%2e%2e/film.json"])
def test_media_only_serves_media(client: TestClient, name: str) -> None:
    film = finished_film(client)
    assert client.get(f"/media/{film['id']}/{name}").status_code == 404


# Command line


def test_doctor_lists_every_engine(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["doctor"]) == 0
    output = capsys.readouterr().out
    for label in ("Claude director", "This computer", "Hugging Face", "demo", "Storyboard"):
        assert label in output


def test_make_writes_a_film(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "build_engines", lambda _settings: {"fake": FakeEngine()})
    output = tmp_path / "film.mp4"
    arguments = ["make", "A boat", "The sea", "--engine", "fake", "--seconds", "1"]
    assert cli.main([*arguments, "--output", str(output)]) == 0
    assert video.duration(output) == pytest.approx(2, abs=0.01)


def test_make_fills_the_length_asked_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "build_engines", lambda _settings: {"fake": FakeEngine()})
    output = tmp_path / "film.mp4"
    arguments = ["make", "A boat", "The sea", "--engine", "fake", "--length", "0:13"]
    assert cli.main([*arguments, "--output", str(output)]) == 0
    assert video.duration(output) == pytest.approx(13, abs=0.05)


def test_an_unclear_length_is_explained(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["make", "A boat", "--length", "25h"])
    assert "24 hours" in capsys.readouterr().err


def test_make_can_ask_claude_for_the_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, director = FakeEngine(), FakeDirector()
    monkeypatch.setattr(cli, "build_engines", lambda _settings: {"fake": engine})
    monkeypatch.setattr(cli, "Director", lambda _model: director)
    picture = tmp_path / "first.png"
    picture.write_bytes(png_bytes())
    arguments = ["make", "A boat", "--direct", "--engine", "fake", "--image", str(picture)]
    assert cli.main([*arguments, "--output", str(tmp_path / "film.mp4")]) == 0
    assert engine.jobs[0].image is not None
    assert director.asked[0][0] == "A boat"


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (["--engine", "nope"], "Unknown engine"),
        (["--engine", "storyboard", "--model", "nope"], "does not have that model"),
        (["--engine", "huggingface"], "HF_TOKEN"),
        (["--engine", "storyboard", "--direct"], "ANTHROPIC_API_KEY"),
        (["--engine", "storyboard", "--image", "missing.png"], "missing.png"),
    ],
)
def test_make_explains_problems(
    arguments: list[str], expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["make", "A boat", *arguments]) == 1
    assert expected in capsys.readouterr().err


def test_serve_starts_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    started: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **options: started.update(options, app=app))
    assert cli.main(["serve", "--no-browser", "--port", "9000"]) == 0
    assert started["port"] == 9000
    assert started["host"] == "127.0.0.1"
