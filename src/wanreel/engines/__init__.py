"""The places a shot can be rendered."""

from __future__ import annotations

from ..config import Settings
from .base import Engine
from .cloud import HuggingFaceEngine
from .demo_space import DemoSpaceEngine
from .local import LocalWanEngine
from .storyboard import StoryboardEngine


def build_engines(settings: Settings) -> dict[str, Engine]:
    engines: tuple[Engine, ...] = (
        LocalWanEngine(),
        HuggingFaceEngine(settings.hf_token, settings.hf_provider),
        DemoSpaceEngine(settings.demo_token),
        StoryboardEngine(),
    )
    return {engine.id: engine for engine in engines}
