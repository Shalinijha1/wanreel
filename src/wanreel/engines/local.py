"""Wan on your own graphics card, through Hugging Face diffusers."""

from __future__ import annotations

import gc
import importlib.util
import logging
import threading
from typing import Any

from PIL import Image

from .. import video
from ..catalog import WAN_1_3B, WAN_5B, ModelSpec
from .base import Availability, Cancelled, EngineError, Progress, RenderJob, raise_if_cancelled

log = logging.getLogger(__name__)

INSTALL_HINT = 'Install the GPU packages first: pip install "wanreel[local]"'
GIB = 1024**3
# The 5B transformer alone is about 10 GB in bfloat16. Below this, even moving
# whole parts of the model on and off the card does not fit, so go layer by layer.
LAYER_OFFLOAD_BELOW_GIB = 14


class LocalWanEngine:
    id = "local"
    label = "This computer"
    summary = "Runs Wan on your own NVIDIA graphics card. Private and free, once downloaded."
    sends_data_to = None
    costs_money = False
    models = (WAN_5B, WAN_1_3B)

    def __init__(self, device: str = "cuda") -> None:
        self._device = device
        self._loaded_repo: str | None = None
        self._text_pipe: Any = None
        self._image_pipe: Any = None

    def availability(self) -> Availability:
        if any(importlib.util.find_spec(name) is None for name in ("torch", "diffusers")):
            return Availability(False, INSTALL_HINT)
        import torch

        if self._device == "cuda" and not torch.cuda.is_available():
            return Availability(False, "Needs an NVIDIA graphics card, and none was found here.")
        return Availability(True, "Ready on this computer")

    def render(self, job: RenderJob, progress: Progress, cancel: threading.Event) -> None:
        import torch

        try:
            self._load(job.model, progress)
            raise_if_cancelled(cancel)
            frames = self._generate(job, progress, cancel)
        except torch.OutOfMemoryError as error:
            self._unload()
            raise EngineError(
                "The graphics card ran out of memory. Try draft quality, a shorter shot, "
                "or the Wan 2.1 1.3B model."
            ) from error
        except OSError as error:
            log.exception("Could not load %s", job.model.repo)
            raise EngineError(
                f"Could not load {job.model.label}. Check your internet connection and free "
                "disk space (the 5B model needs about 35 GB)."
            ) from error
        video.write_frames(frames, job.output, (job.width, job.height), job.model.fps)

    def _load(self, model: ModelSpec, progress: Progress) -> None:
        if self._loaded_repo == model.repo:
            return
        self._unload()
        progress(None, f"Loading {model.label} (the first time downloads it)")
        import torch
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline

        # The video decoder loses visible detail in half precision, so keep it in float32.
        vae = AutoencoderKLWan.from_pretrained(
            model.repo, subfolder="vae", torch_dtype=torch.float32
        )
        pipe = WanPipeline.from_pretrained(model.repo, vae=vae, torch_dtype=torch.bfloat16)
        pipe.vae.enable_tiling()
        pipe.set_progress_bar_config(disable=True)
        self._text_pipe = pipe
        if model.from_image:
            self._image_pipe = WanImageToVideoPipeline(
                **{**pipe.components, "image_encoder": None, "image_processor": None},
                expand_timesteps=pipe.config.expand_timesteps,
            )
            self._image_pipe.set_progress_bar_config(disable=True)
        self._loaded_repo = model.repo

    def _place(self, pipe: Any) -> None:
        """Move the parts to the card as they are needed. Only one pipeline can own the hooks."""
        import torch

        if self._device != "cuda":
            pipe.to(self._device)
            return
        for other in (self._text_pipe, self._image_pipe):
            if other is not None:
                other.remove_all_hooks()
        total = torch.cuda.get_device_properties(0).total_memory / GIB
        if total < LAYER_OFFLOAD_BELOW_GIB:
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.enable_model_cpu_offload()

    def _generate(
        self, job: RenderJob, progress: Progress, cancel: threading.Event
    ) -> list[Image.Image]:
        import torch

        pipe = self._text_pipe if job.image is None else self._image_pipe
        if pipe is None:
            raise EngineError(f"{job.model.label} cannot start from a picture.")
        self._place(pipe)

        def on_step(
            _pipe: Any, step: int, _timestep: Any, values: dict[str, Any]
        ) -> dict[str, Any]:
            if cancel.is_set():
                raise Cancelled
            done = step + 1
            message = "Decoding" if done == job.steps else f"Step {done} of {job.steps}"
            progress(done / (job.steps + 1), message)
            return values

        inputs: dict[str, Any] = {}
        if job.image is not None:
            with Image.open(job.image) as picture:
                inputs["image"] = picture.convert("RGB")
        progress(0.0, "Reading the prompt")
        result = pipe(
            prompt=job.prompt,
            negative_prompt=job.model.negative_prompt,
            width=job.width,
            height=job.height,
            num_frames=job.frames,
            num_inference_steps=job.steps,
            guidance_scale=job.model.guidance,
            generator=torch.Generator("cpu").manual_seed(job.seed),
            callback_on_step_end=on_step,
            output_type="pil",
            **inputs,
        )
        return result.frames[0]

    def _unload(self) -> None:
        self._text_pipe = self._image_pipe = self._loaded_repo = None
        gc.collect()
        if self._device == "cuda":
            import torch

            torch.cuda.empty_cache()
