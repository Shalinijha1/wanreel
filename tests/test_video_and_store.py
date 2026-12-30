from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from helpers import FPS, SIZE, close_to, film_request, middle_colour, png_bytes, write_clip
from PIL import Image

from wanreel import video
from wanreel.models import Film, Shot
from wanreel.store import BadImage, FilmStore

RED, GREEN = (200, 30, 30), (30, 160, 60)


def frame_count(path: Path) -> int:
    return round(video.duration(path) * FPS)


def test_the_last_frame_is_the_end_of_the_clip(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    colours = [RED] * 8 + [GREEN]
    video.write_frames((Image.new("RGB", SIZE, c) for c in colours), clip, SIZE, FPS)
    assert close_to(middle_colour(video.last_frame(clip, tmp_path / "last.png")), GREEN, 20)


def test_the_last_frame_of_a_clip_longer_than_a_second(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    colours = [RED] * 30 + [GREEN] * 2
    video.write_frames((Image.new("RGB", SIZE, c) for c in colours), clip, SIZE, FPS)
    assert close_to(middle_colour(video.last_frame(clip, tmp_path / "last.png")), GREEN, 20)


def test_joining_drops_the_repeated_frame_of_a_chained_shot(tmp_path: Path) -> None:
    first = write_clip(tmp_path / "a.mp4", RED, 9)
    second = write_clip(tmp_path / "b.mp4", GREEN, 9)
    cut, chained = tmp_path / "cut.mp4", tmp_path / "chained.mp4"
    video.join([video.Clip(first), video.Clip(second)], cut, SIZE, FPS)
    video.join([video.Clip(first), video.Clip(second, True)], chained, SIZE, FPS)
    assert frame_count(cut) == 18
    assert frame_count(chained) == 17


def test_joining_accepts_clips_of_different_sizes(tmp_path: Path) -> None:
    clips = [
        video.Clip(write_clip(tmp_path / "a.mp4", RED, 9)),
        video.Clip(write_clip(tmp_path / "b.mp4", GREEN, 9, (64, 96))),
    ]
    output = tmp_path / "film.mp4"
    video.join(clips, output, SIZE, FPS)
    with Image.open(video.last_frame(output, tmp_path / "last.png")) as image:
        assert image.size == SIZE


def test_a_broken_clip_gives_a_readable_error(tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"<html>busy</html>")
    with pytest.raises(video.VideoError):
        video.duration(broken)
    with pytest.raises(video.VideoError):
        video.last_frame(broken, tmp_path / "last.png")


def test_only_real_mp4_files_pass_the_check(tmp_path: Path) -> None:
    video.check(write_clip(tmp_path / "good.mp4"))
    playlist = tmp_path / "list.mp4"
    playlist.write_text("#EXTM3U\n#EXTINF:1,\ngood.mp4\n#EXT-X-ENDLIST\n", encoding="utf-8")
    with pytest.raises(video.VideoError) as caught:
        video.check(playlist)
    assert str(tmp_path) not in str(caught.value)


def test_oversized_clips_fail_the_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(video, "MAX_CLIP_BYTES", 10)
    with pytest.raises(video.VideoError, match="too large"):
        video.check(write_clip(tmp_path / "clip.mp4"))


def test_samples_are_spread_through_the_clip(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    colours = [RED] * 16 + [GREEN] * 16
    video.write_frames((Image.new("RGB", SIZE, c) for c in colours), clip, SIZE, FPS)
    samples = video.sample_frames(clip, tmp_path, 4)
    assert close_to(middle_colour(samples[0]), RED, 20)
    assert close_to(middle_colour(samples[3]), GREEN, 20)


def test_a_picture_is_cropped_to_fill_the_frame(tmp_path: Path) -> None:
    source = tmp_path / "tall.png"
    source.write_bytes(png_bytes("teal", (100, 400)))
    with Image.open(video.fit_image(source, tmp_path / "fit.png", (160, 96))) as image:
        assert image.size == (160, 96)


def film(store: FilmStore) -> Film:
    request = film_request("A boat")
    shots = tuple(Shot(**shot.model_dump()) for shot in request.shots)
    made = Film(**request.model_dump(exclude={"shots", "seed"}), shots=shots)
    store.save(made)
    return made


def test_films_survive_a_restart(store: FilmStore) -> None:
    saved = film(store)
    assert store.load_all() == (saved,)


@pytest.mark.parametrize("content", [b"{broken", b"\xff\xfe\x00", b""])
def test_an_unreadable_film_does_not_hide_the_others(store: FilmStore, content: bytes) -> None:
    good, bad = film(store), film(store)
    (store.folder(bad.id) / "film.json").write_bytes(content)
    assert store.load_all() == (good,)


def test_a_film_that_is_in_use_is_not_half_deleted(
    store: FilmStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = film(store)

    def in_use(*_args: object) -> None:
        raise PermissionError("in use")

    with monkeypatch.context() as locked:
        locked.setattr("wanreel.store.os.replace", in_use)
        with pytest.raises(PermissionError):
            store.delete(saved.id)
    assert store.load_all() == (saved,)


@pytest.mark.parametrize("film_id", ["..", "../../etc", "ABCDEF123456", "", "0" * 13])
def test_only_real_ids_reach_the_disk(store: FilmStore, film_id: str) -> None:
    with pytest.raises(ValueError, match="Not a film id"):
        store.folder(film_id)
    assert store.media(film_id, "film-1.mp4") is None
    assert store.upload(film_id) is None


@pytest.mark.parametrize("name", ["film.json", "../x.mp4", "..\\x.mp4", "a.mp4/..", "c:x.mp4"])
def test_only_video_and_picture_files_are_served(store: FilmStore, name: str) -> None:
    assert store.media(film(store).id, name) is None


def test_uploads_are_re_encoded_without_camera_data(store: FilmStore) -> None:
    source = Image.new("RGB", (60, 40), "teal")
    exif = Image.Exif()
    exif[0x010F] = "SecretCamera"
    buffer = BytesIO()
    source.save(buffer, "JPEG", exif=exif)
    path = store.upload(store.add_upload(buffer.getvalue()))
    assert path is not None
    assert b"SecretCamera" not in path.read_bytes()


def test_large_pictures_are_made_smaller(store: FilmStore) -> None:
    path = store.upload(store.add_upload(png_bytes(size=(4000, 1000))))
    with Image.open(path) as image:
        assert image.size == (2048, 512)


@pytest.mark.parametrize("content", [b"", b"not a picture", b"<svg></svg>", b"GIF89a" + b"0" * 40])
def test_files_that_are_not_pictures_are_refused(store: FilmStore, content: bytes) -> None:
    with pytest.raises(BadImage):
        store.add_upload(content)


def test_huge_pictures_are_refused(store: FilmStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("wanreel.store.MAX_IMAGE_PIXELS", 100)
    with pytest.raises(BadImage, match="too large"):
        store.add_upload(png_bytes())
