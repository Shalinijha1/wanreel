"""Everything that touches ffmpeg: writing, sampling and joining clips."""

from __future__ import annotations

import logging
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageOps

log = logging.getLogger(__name__)

FFMPEG_TIMEOUT_SECONDS = 600
TIMEOUT_PER_VIDEO_SECOND = 10
MAX_CLIP_BYTES = 500 * 1024 * 1024
H264 = ("-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p")


class VideoError(Exception):
    """ffmpeg could not read or write a clip."""


@dataclass(frozen=True)
class Clip:
    """`frames` cuts the clip to an exact length. Without it the whole clip is used."""

    path: Path
    continues_previous: bool = False
    frames: int | None = None


def _run_ffmpeg(args: Sequence[str], video_seconds: float = 0) -> None:
    timeout = FFMPEG_TIMEOUT_SECONDS + video_seconds * TIMEOUT_PER_VIDEO_SECOND
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args]
    try:
        result = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as error:
        raise VideoError("ffmpeg took too long and was stopped.") from error
    if result.returncode != 0:
        # ffmpeg's own words can hold full file paths, so they go to the log only.
        log.warning("ffmpeg failed: %s", result.stderr.decode("utf-8", "replace").strip())
        raise VideoError("A video file could not be read or written.")


def write_frames(
    frames: Iterable[Image.Image], path: Path, size: tuple[int, int], fps: int
) -> None:
    writer = imageio_ffmpeg.write_frames(
        str(path), size, fps=fps, codec="libx264", quality=8, macro_block_size=2
    )
    writer.send(None)
    try:
        for frame in frames:
            writer.send(frame.convert("RGB").tobytes())
    finally:
        writer.close()


def duration(path: Path) -> float:
    try:
        _, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
    except (RuntimeError, OSError) as error:
        raise VideoError("That clip is not a readable video.") from error
    return float(seconds)


def count_frames(path: Path, fps: int) -> int:
    """How many frames the clip fills at `fps`, whatever rate it was saved at."""
    return round(duration(path) * fps)


def check(path: Path) -> None:
    """Make sure a file from another computer really is a video before it is used.

    Only the MP4 reader is allowed. Others, such as playlists, can point to more files.
    """
    if path.stat().st_size > MAX_CLIP_BYTES:
        raise VideoError("That clip is too large.")
    _run_ffmpeg(["-f", "mp4", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"])


def last_frame(path: Path, output: Path) -> Path:
    """Save the final frame, which is where a chained shot picks up."""
    _run_ffmpeg(["-sseof", "-1", "-i", str(path), "-update", "1", "-q:v", "1", str(output)])
    if not output.exists():
        raise VideoError("Could not read the last frame of the previous shot.")
    return output


def poster(path: Path, output: Path) -> Path:
    _run_ffmpeg(
        ["-i", str(path), "-frames:v", "1", "-vf", "scale=-2:360", "-q:v", "3", str(output)]
    )
    return output


def sample_frames(path: Path, folder: Path, count: int) -> tuple[Path, ...]:
    """Save `count` frames spread evenly through the clip."""
    length = duration(path)
    outputs = tuple(folder / f"sample-{index}.jpg" for index in range(count))
    for index, output in enumerate(outputs):
        moment = length * (index + 0.5) / count
        _run_ffmpeg(
            [
                *("-ss", f"{moment:.3f}", "-i", str(path), "-frames:v", "1"),
                *("-vf", "scale=-2:480", "-q:v", "3", str(output)),
            ]
        )
    return outputs


def fit_image(source: Path, output: Path, size: tuple[int, int]) -> Path:
    """Crop a picture to fill the frame, the way a camera would see it."""
    with Image.open(source) as image:
        upright = ImageOps.exif_transpose(image).convert("RGB")
        ImageOps.fit(upright, size, Image.Resampling.LANCZOS).save(output)
    return output


def join(
    clips: Sequence[Clip],
    output: Path,
    size: tuple[int, int],
    fps: int,
    before_clip: Callable[[int], None] = lambda _index: None,
) -> None:
    """Cut the clips together at one size and frame rate.

    Each clip is converted by itself and the results are then copied into one file, so
    memory use stays the same for three clips or three thousand.
    """
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="join-") as folder:
        scratch = Path(folder)
        names = [f"{index:06}.mp4" for index in range(len(clips))]
        for index, (clip, name) in enumerate(zip(clips, names, strict=True)):
            before_clip(index)
            _convert(clip, scratch / name, size, fps)
        listing = scratch / "clips.txt"
        listing.write_text("".join(f"file '{name}'\n" for name in names), encoding="utf-8")
        frames = sum(clip.frames or 0 for clip in clips)
        copied = ("-map", "0:v:0", "-c", "copy", "-movflags", "+faststart", str(output))
        _run_ffmpeg(["-f", "concat", "-i", str(listing), *copied], frames / fps)


def _convert(clip: Clip, output: Path, size: tuple[int, int], fps: int) -> None:
    """A chained clip opens on the last frame of the one before, so that frame is dropped.

    Otherwise the picture would stick for a moment at every join.
    """
    width, height = size
    trim = "trim=start_frame=1,setpts=PTS-STARTPTS," if clip.continues_previous else ""
    # A clip that is a little short holds its last frame, so the film keeps its length.
    hold = ",tpad=stop=-1:stop_mode=clone" if clip.frames else ""
    look = (
        f"{trim}scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps={fps}{hold},setsar=1,format=yuv420p"
    )
    cut = ("-frames:v", str(clip.frames)) if clip.frames else ()
    seconds = (clip.frames or 0) / fps
    _run_ffmpeg(["-i", str(clip.path), "-vf", look, "-an", *cut, *H264, str(output)], seconds)
