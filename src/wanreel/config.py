"""Settings, read once from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CLAUDE_MODEL = "claude-opus-5-6"
LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    claude_model: str = DEFAULT_CLAUDE_MODEL
    hf_token: str | None = None
    # Kept apart from hf_token, which can spend money: this one is sent to a public demo.
    demo_token: str | None = None
    hf_provider: str = "auto"
    allowed_hosts: tuple[str, ...] = LOCAL_HOSTS

    @property
    def films_dir(self) -> Path:
        return self.data_dir / "films"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Settings:
        extra_hosts = tuple(h.strip() for h in env.get("WANREEL_HOSTS", "").split(",") if h.strip())
        return cls(
            data_dir=Path(env.get("WANREEL_DATA") or Path.home() / "WanReel"),
            claude_model=env.get("WANREEL_CLAUDE_MODEL") or DEFAULT_CLAUDE_MODEL,
            hf_token=env.get("HF_TOKEN") or None,
            demo_token=env.get("WANREEL_DEMO_TOKEN") or None,
            hf_provider=env.get("WANREEL_HF_PROVIDER") or "auto",
            allowed_hosts=LOCAL_HOSTS + extra_hosts,
        )
