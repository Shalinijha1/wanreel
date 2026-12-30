"""Wan 2.2 on rented GPUs, through Hugging Face Inference Providers."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from .. import video
from ..catalog import WAN_5B_CLOUD, WAN_14B_CLOUD, WAN_14B_IMAGE_CLOUD
from .base import Availability, EngineError, Progress, RenderJob, raise_if_cancelled

log = logging.getLogger(__name__)

TIMEOUT_SECONDS = 900
HTTP_MESSAGES = {
    401: "Hugging Face did not accept your token. Check HF_TOKEN.",
    402: "Your Hugging Face account is out of credits for this model.",
    403: "Your token is not allowed to call Inference Providers. Turn that permission on.",
    429: "Hugging Face is limiting requests right now. Wait a minute and retake the shot.",
}


def _default_client(token: str, provider: str) -> Any:
    from huggingface_hub import InferenceClient

    return InferenceClient(provider=provider, api_key=token, timeout=TIMEOUT_SECONDS)


class HuggingFaceEngine:
    id = "huggingface"
    label = "Hugging Face cloud"
    summary = "Real Wan 2.2 on rented GPUs. Each shot is charged to your Hugging Face account."
    sends_data_to = "Hugging Face and its GPU provider"
    costs_money = True
    models = (WAN_5B_CLOUD, WAN_14B_CLOUD, WAN_14B_IMAGE_CLOUD)

    def __init__(
        self,
        token: str | None,
        provider: str = "auto",
        client_factory: Callable[[str, str], Any] = _default_client,
    ) -> None:
        self._token = token
        self._provider = provider
        self._client_factory = client_factory

    def availability(self) -> Availability:
        if not self._token:
            return Availability(False, "Set HF_TOKEN to a Hugging Face token, then restart.")
        return Availability(True, "Ready, using your Hugging Face token")

    def render(self, job: RenderJob, progress: Progress, cancel: threading.Event) -> None:
        if not self._token:
            raise EngineError(self.availability().detail)
        progress(None, "Rendering in the cloud. This can take a few minutes")
        raise_if_cancelled(cancel)
        # A request cannot be called back once sent. It is paid for, so its result is kept
        # even when the person has pressed Stop meanwhile.
        content = self._request(self._client_factory(self._token, self._provider), job)
        job.output.write_bytes(content)
        try:
            video.check(job.output)
        except video.VideoError as error:
            job.output.unlink(missing_ok=True)
            raise EngineError("The provider sent back something that is not a video.") from error

    def _request(self, client: Any, job: RenderJob) -> bytes:
        from huggingface_hub.errors import HfHubHTTPError, InferenceTimeoutError

        shared = {
            "model": job.model.repo,
            "num_frames": job.frames,
            "num_inference_steps": job.steps,
            "guidance_scale": job.model.guidance,
            "seed": job.seed,
        }
        try:
            if job.image is not None:
                return client.image_to_video(
                    job.image.read_bytes(),
                    prompt=job.prompt,
                    negative_prompt=job.model.negative_prompt,
                    **shared,
                )
            return client.text_to_video(
                job.prompt, negative_prompt=[job.model.negative_prompt], **shared
            )
        except InferenceTimeoutError as error:
            raise EngineError(
                "The provider took too long. Retake the shot to try again."
            ) from error
        except HfHubHTTPError as error:
            status = getattr(error.response, "status_code", None)
            log.warning("Hugging Face request failed with status %s: %s", status, error)
            fallback = f"The provider refused the request (error {status or 'unknown'})."
            raise EngineError(HTTP_MESSAGES.get(status, fallback)) from error
        except Exception as error:  # connection and provider lookup errors vary by library
            log.warning("Hugging Face request failed: %s", error)
            raise EngineError(
                "Could not reach a provider for this model. Try another one."
            ) from error
