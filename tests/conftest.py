from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from helpers import FakeEngine

from wanreel.config import Settings
from wanreel.store import FilmStore
from wanreel.studio import Studio


@pytest.fixture(autouse=True)
def _no_real_accounts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep a developer's own keys and sign-ins out of the tests."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "no-anthropic"))
    monkeypatch.setenv("WANREEL_DATA", str(tmp_path / "data"))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture
def store(settings: Settings) -> FilmStore:
    return FilmStore(settings.films_dir, settings.uploads_dir)


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def studio(engine: FakeEngine, store: FilmStore) -> Iterator[Studio]:
    studio = Studio({"fake": engine}, store)
    studio.start()
    yield studio
    engine.gate.set()
    studio.stop()
