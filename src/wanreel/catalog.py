"""Facts about each video model: sizes, frame rate and frame-count rules.

The Wan numbers come from `wan/configs` in https://github.com/Wan-Video/Wan2.2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .models import MAX_SHOT_SECONDS, Quality, Shape

Size = tuple[int, int]

# English version of `sample_neg_prompt` in Wan's shared config.
WAN_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
    "in the background, walking backwards"
)
# A shot that holds longer than this drags, even where the model could go on.
LONGEST_PLANNED_SECONDS = 10.0
LTX_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"


@dataclass(frozen=True)
class ModelSpec:
    """`draft` and `final` are landscape sizes; portrait swaps them.

    `max_seconds` is the longest single render. Models that start from an image can go
    past it, because a longer shot is made in parts.
    """

    id: str
    label: str
    repo: str
    fps: int
    draft: Size
    final: Size
    draft_steps: int
    final_steps: int
    guidance: float
    max_seconds: float
    frame_step: int = 4
    from_text: bool = True
    from_image: bool = True
    portrait: bool = True
    negative_prompt: str = WAN_NEGATIVE_PROMPT
    note: str = ""

    def size(self, shape: Shape, quality: Quality) -> Size:
        width, height = self.final if quality is Quality.FINAL else self.draft
        return (width, height) if shape is Shape.LANDSCAPE else (height, width)

    def steps(self, quality: Quality) -> int:
        return self.final_steps if quality is Quality.FINAL else self.draft_steps

    @property
    def planned_seconds(self) -> float:
        return min(self.max_seconds, LONGEST_PLANNED_SECONDS)

    @property
    def most_frames(self) -> int:
        return int(self.max_seconds * self.fps // self.frame_step) * self.frame_step + 1

    def frames(self, wanted: int) -> int:
        """The smallest count that covers `wanted` frames and that the model accepts.

        Models take a multiple of `frame_step`, plus one.
        """
        blocks = max(1, math.ceil((wanted - 1) / self.frame_step))
        return min(blocks * self.frame_step + 1, self.most_frames)


WAN_5B = ModelSpec(
    id="wan2.2-5b",
    label="Wan 2.2 5B",
    repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    fps=24,
    draft=(832, 480),
    final=(1280, 704),
    draft_steps=25,
    final_steps=50,
    guidance=5.0,
    max_seconds=5.0,
    note="Text or image to video. About 16 GB of GPU memory for drafts, 24 GB for final.",
)
WAN_1_3B = ModelSpec(
    id="wan2.1-1.3b",
    label="Wan 2.1 1.3B",
    repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    fps=16,
    draft=(832, 480),
    final=(832, 480),
    draft_steps=25,
    final_steps=50,
    guidance=5.0,
    max_seconds=5.0,
    from_image=False,
    note="Text only. The smallest Wan model: about 8 GB of GPU memory.",
)
WAN_5B_CLOUD = ModelSpec(
    id="wan2.2-5b",
    label="Wan 2.2 5B",
    repo="Wan-AI/Wan2.2-TI2V-5B",
    fps=24,
    draft=(1280, 704),
    final=(1280, 704),
    draft_steps=25,
    final_steps=40,
    guidance=5.0,
    max_seconds=5.0,
    from_image=False,
    portrait=False,
    note="Text only through this route. Cheaper than the 14B models.",
)
WAN_14B_CLOUD = ModelSpec(
    id="wan2.2-14b",
    label="Wan 2.2 14B",
    repo="Wan-AI/Wan2.2-T2V-A14B",
    fps=16,
    draft=(1280, 720),
    final=(1280, 720),
    draft_steps=20,
    final_steps=27,
    guidance=3.5,
    max_seconds=5.0,
    from_image=False,
    portrait=False,
    note="Text only. The best picture quality of the Wan 2.2 family.",
)
WAN_14B_IMAGE_CLOUD = ModelSpec(
    id="wan2.2-14b-image",
    label="Wan 2.2 14B from image",
    repo="Wan-AI/Wan2.2-I2V-A14B",
    fps=16,
    draft=(1280, 720),
    final=(1280, 720),
    draft_steps=20,
    final_steps=27,
    guidance=3.5,
    max_seconds=5.0,
    from_text=False,
    note="Needs a first-frame picture, and carries it through chained shots.",
)
LTX_FREE = ModelSpec(
    id="ltx-video",
    label="LTX-Video 13B distilled",
    repo="Lightricks/ltx-video-distilled",
    fps=30,
    draft=(704, 512),
    final=(1024, 576),
    draft_steps=8,
    final_steps=8,
    guidance=1.0,
    max_seconds=8.0,
    frame_step=8,
    negative_prompt=LTX_NEGATIVE_PROMPT,
    note="Text or image to video.",
)
STORYBOARD = ModelSpec(
    id="storyboard",
    label="Storyboard cards",
    repo="",
    fps=12,
    draft=(832, 480),
    final=(1280, 720),
    draft_steps=1,
    final_steps=1,
    guidance=0.0,
    max_seconds=MAX_SHOT_SECONDS,
    frame_step=1,
    negative_prompt="",
    note="Moving title cards that show the order and timing. No AI pictures.",
)
