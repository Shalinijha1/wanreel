"""Films on disk: one folder each, holding film.json and its clips."""

from __future__ import annotations

import logging
import os
import re
import shutil
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .models import Film, new_id

log = logging.getLogger(__name__)

RECORD = "film.json"
DELETED = "deleted-"
ID_PATTERN = re.compile(r"[0-9a-f]{12}")
MEDIA_PATTERN = re.compile(r"[a-z0-9-]+\.(mp4|jpg)")
IMAGE_FORMATS = ("PNG", "JPEG", "WEBP")
MAX_IMAGE_SIDE = 2048
MAX_IMAGE_PIXELS = 50_000_000


class BadImage(Exception):
    """The uploaded file is not a picture we can use."""


class FilmStore:
    def __init__(self, films_dir: Path, uploads_dir: Path) -> None:
        self._films = films_dir
        self._uploads = uploads_dir
        for folder in (films_dir, uploads_dir):
            folder.mkdir(parents=True, exist_ok=True)
        for leftover in films_dir.glob(f"{DELETED}*"):
            shutil.rmtree(leftover, ignore_errors=True)

    def folder(self, film_id: str) -> Path:
        if not ID_PATTERN.fullmatch(film_id):
            raise ValueError("Not a film id")
        return self._films / film_id

    def save(self, film: Film) -> None:
        folder = self.folder(film.id)
        folder.mkdir(exist_ok=True)
        draft = folder / f"{RECORD}.tmp"
        draft.write_text(film.model_dump_json(), encoding="utf-8")
        os.replace(draft, folder / RECORD)

    def load_all(self) -> tuple[Film, ...]:
        films: list[Film] = []
        for record in self._films.glob(f"*/{RECORD}"):
            if not ID_PATTERN.fullmatch(record.parent.name):
                continue
            try:
                films.append(Film.model_validate_json(record.read_text(encoding="utf-8")))
            except (ValueError, OSError) as error:
                log.warning("Skipping unreadable film %s: %s", record, error)
        return tuple(films)

    def delete(self, film_id: str) -> None:
        """Rename first: on Windows that fails while a video is open, before anything is lost."""
        doomed = self._films / f"{DELETED}{film_id}"
        os.replace(self.folder(film_id), doomed)
        shutil.rmtree(doomed, ignore_errors=True)

    def media(self, film_id: str, name: str) -> Path | None:
        if not ID_PATTERN.fullmatch(film_id) or not MEDIA_PATTERN.fullmatch(name):
            return None
        path = self._films / film_id / name
        return path if path.is_file() else None

    def add_upload(self, content: bytes) -> str:
        """Re-encode an uploaded picture, which also drops its location and camera data."""
        try:
            with Image.open(BytesIO(content), formats=IMAGE_FORMATS) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise BadImage("That picture is too large. Use one under 50 megapixels.")
                clean = ImageOps.exif_transpose(image).convert("RGB")
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
            raise BadImage("That file is not a PNG, JPEG or WebP picture.") from error
        clean.info.clear()
        clean.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        upload_id = new_id()
        clean.save(self._uploads / f"{upload_id}.png")
        return upload_id

    def upload(self, upload_id: str) -> Path | None:
        if not ID_PATTERN.fullmatch(upload_id):
            return None
        path = self._uploads / f"{upload_id}.png"
        return path if path.is_file() else None

    def delete_upload(self, upload_id: str) -> None:
        path = self.upload(upload_id)
        if path is not None:
            path.unlink(missing_ok=True)
