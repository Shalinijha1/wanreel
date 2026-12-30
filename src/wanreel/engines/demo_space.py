"""Free AI video from Lightricks' public LTX-Video demo on Hugging Face Spaces."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import video
from ..catalog import LTX_FREE
from .base import Availability, Cancelled, EngineError, Progress, RenderJob

log = logging.getLogger(__name__)

POLL_SECONDS = 1.0
TIMEOUT_SECONDS = 600
# The demo drops a request after a minute without a free GPU, so ask again a few times.
ATTEMPTS = 4
NO_GPU = "no gpu was available"


def _default_client(space: str, token: str | None, downloads: str) -> Any:
    from gradio_client import Client

    # False, not None: None makes the library send a token saved by `hf auth login`.
    return Client(space, token=token or False, download_files=downloads, verbose=False)


def _video_path(result: Any, downloads: str) -> Path:
    """The demo answers with (video, seed), where video is a path or {"video": path}.

    The path comes from another computer, so it only counts when it is inside the folder
    this request downloaded to. That is checked before the disk is touched, because on
    Windows even looking at a \\\\server\\share path contacts that server.
    """
    first = result[0] if isinstance(result, (list, tuple)) and result else result
    path = first.get("video") if isinstance(first, dict) else first
    if isinstance(path, str):
        clip = Path(os.path.abspath(path))
        folders = (os.path.abspath(downloads), os.path.realpath(downloads))
        if any(clip.is_relative_to(folder) for folder in folders) and clip.is_file():
            return clip
    raise EngineError("The demo finished without sending a video. Retake the shot.")


def _explain(error: Exception) -> str:
    text = str(error)
    if "quota" in text.lower():
        return (
            "Your free time on the demo is used up for today. Try again tomorrow, or set "
            "WANREEL_DEMO_TOKEN to a free Hugging Face token to get more."
        )
    if NO_GPU in text.lower():
        return (
            "The free demo has no GPU free right now. Try again later, or set "
            "WANREEL_DEMO_TOKEN to a free Hugging Face token to move up the line."
        )
    return "The free demo could not make this shot. It may be busy, so try again in a minute."


class DemoSpaceEngine:
    id = "demo"
    label = "Free online demo"
    summary = (
        "Real AI video from Lightricks' public LTX-Video demo. Without a token you get about one "
        "shot a day."
    )
    sends_data_to = "Lightricks' public demo on Hugging Face"
    costs_money = False
    models = (LTX_FREE,)

    def __init__(
        self,
        token: str | None = None,
        client_factory: Callable[[str, str | None, str], Any] = _default_client,
    ) -> None:
        self._token = token
        self._client_factory = client_factory

    def availability(self) -> Availability:
        if self._token:
            return Availability(True, "Ready, using your Hugging Face token")
        return Availability(True, "Ready for about one shot a day. Set WANREEL_DEMO_TOKEN for more")

    def render(self, job: RenderJob, progress: Progress, cancel: threading.Event) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as downloads:
            progress(None, "Connecting to the demo")
            try:
                client = self._client_factory(job.model.repo, self._token, downloads)
                clip = _video_path(self._ask(client, job, progress, cancel), downloads)
            except (Cancelled, EngineError):
                raise
            except Exception as error:  # gradio_client raises many unrelated types
                log.warning("Demo render failed: %s", error)
                raise EngineError(_explain(error)) from error
            shutil.copyfile(clip, job.output)
        try:
            video.check(job.output)
        except video.VideoError as error:
            job.output.unlink(missing_ok=True)
            raise EngineError("The demo sent back something that is not a video.") from error

    def _ask(self, client: Any, job: RenderJob, progress: Progress, cancel: threading.Event) -> Any:
        for attempt in range(1, ATTEMPTS + 1):
            call = client.submit(**self._inputs(job))
            self._wait(call, progress, cancel)
            try:
                return call.result()
            except Exception as error:  # gradio_client raises many unrelated types
                if attempt == ATTEMPTS or NO_GPU not in str(error).lower():
                    raise
                log.info("No GPU free on attempt %d of %d", attempt, ATTEMPTS)
                progress(None, f"No GPU free yet, asking again ({attempt} of {ATTEMPTS - 1})")
        raise AssertionError("unreachable")

    def _inputs(self, job: RenderJob) -> dict[str, Any]:
        shared = {
            "prompt": job.prompt,
            "negative_prompt": job.model.negative_prompt,
            "input_video_filepath": None,
            "height_ui": job.height,
            "width_ui": job.width,
            "duration_ui": round(job.seconds, 1),
            "ui_frames_to_use": 9,
            "seed_ui": job.seed,
            "randomize_seed": False,
            "ui_guidance_scale": job.model.guidance,
            "improve_texture_flag": True,
        }
        if job.image is None:
            text_only = {"input_image_filepath": None, "mode": "text-to-video"}
            return {**shared, **text_only, "api_name": "/text_to_video"}
        from gradio_client import handle_file

        from_image = {"input_image_filepath": handle_file(str(job.image)), "mode": "image-to-video"}
        return {**shared, **from_image, "api_name": "/image_to_video"}

    def _wait(self, call: Any, progress: Progress, cancel: threading.Event) -> None:
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while not call.done():
            if cancel.is_set():
                call.cancel()
                raise Cancelled
            if time.monotonic() > deadline:
                call.cancel()
                raise EngineError("The free demo took too long. Try again in a few minutes.")
            rank = getattr(call.status(), "rank", None)
            progress(None, f"In line, {rank} ahead of you" if rank else "Rendering online")
            cancel.wait(POLL_SECONDS)
