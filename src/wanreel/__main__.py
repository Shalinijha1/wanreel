"""Command line: `wanreel` opens the app, `wanreel make` renders without a browser."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import threading
import time
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .config import Settings
from .director import SETUP_HINT, Director, DirectorError
from .engines import build_engines
from .lengths import LengthError, fit, parse_length
from .models import ACTIVE, FilmRequest, Quality, Shape, ShotDraft, Status
from .store import BadImage, FilmStore
from .studio import Studio, StudioError

DEFAULT_PORT = 7862
EVERY_ADDRESS = ("0.0.0.0", "::")  # noqa: S104 - only compared, never the default
BROWSER_DELAY_SECONDS = 1.5
POLL_SECONDS = 0.5


def _say(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def _length(text: str) -> float:
    try:
        return parse_length(text)
    except LengthError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wanreel", description="Turn an idea into a film of any length."
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command")

    serve = commands.add_parser("serve", help="open the app (the default)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument("--no-browser", action="store_true")

    commands.add_parser("doctor", help="show what is ready on this computer")

    make = commands.add_parser("make", help="render a film from the command line")
    make.add_argument("prompts", nargs="+", help="one prompt per shot, or one idea with --direct")
    make.add_argument("--direct", action="store_true", help="let Claude plan the shots")
    make.add_argument("--engine", default="demo", help="local, huggingface, demo or storyboard")
    make.add_argument("--model", help="defaults to the engine's first model")
    make.add_argument("--seconds", type=float, default=4.0, help="length of each shot")
    make.add_argument(
        "--length", type=_length, help="length of the whole film, like 90s, 2m or 1h30m"
    )
    make.add_argument("--shape", type=Shape, choices=list(Shape), default=Shape.LANDSCAPE)
    make.add_argument("--quality", type=Quality, choices=list(Quality), default=Quality.DRAFT)
    make.add_argument("--image", type=Path, help="picture to use as the first frame")
    make.add_argument("--seed", type=int)
    make.add_argument("--output", type=Path, default=Path("film.mp4"))
    return parser


def _serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from .app import create_app

    shown_host = "127.0.0.1" if args.host in EVERY_ADDRESS else args.host
    url = f"http://{shown_host}:{args.port}"
    if not args.no_browser:
        timer = threading.Timer(BROWSER_DELAY_SECONDS, webbrowser.open, (url,))
        timer.daemon = True
        timer.start()
    _say(f"WanReel is running at {url}. Press Ctrl+C to stop.")
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="warning")
    return 0


def _doctor(settings: Settings) -> int:
    _say(f"WanReel {__version__}. Films are kept in {settings.films_dir}")
    ready = Director(settings.claude_model).ready()
    _say(f"  {'ready ' if ready else 'not set'}  Claude director: {'' if ready else SETUP_HINT}")
    for engine in build_engines(settings).values():
        state = engine.availability()
        _say(f"  {'ready ' if state.ready else 'not set'}  {engine.label}: {state.detail}")
    return 0


def _make(args: argparse.Namespace, settings: Settings) -> int:
    engines = build_engines(settings)
    if args.engine not in engines:
        raise StudioError(f"Unknown engine. Choose from: {', '.join(engines)}.")
    model = args.model or engines[args.engine].models[0].id
    spec = next((m for m in engines[args.engine].models if m.id == model), None)
    if spec is None:
        raise StudioError(f"{engines[args.engine].label} does not have that model.")
    store = FilmStore(settings.films_dir, settings.uploads_dir)
    image = store.add_upload(args.image.read_bytes()) if args.image else None
    title = "Untitled film"
    shots = tuple(ShotDraft(prompt=text, seconds=args.seconds) for text in args.prompts)
    if args.direct:
        _say("Claude is planning the shots...")
        idea, picture = " ".join(args.prompts), store.upload(image) if image else None
        director = Director(settings.claude_model)
        for plan in director.plan(idea, spec, args.shape, picture, seconds=args.length):
            title, shots = plan.title, plan.shots
            _say(f"{plan.title}: {len(shots)} shots planned")
    elif args.length:
        shots = fit(shots, args.length, spec)
    studio = Studio(engines, store)
    studio.start(recover=False)  # the app may be open and rendering its own films
    film = studio.create(
        FilmRequest(
            title=title,
            engine=args.engine,
            model=model,
            shape=args.shape,
            quality=args.quality,
            seed=args.seed,
            image=image,
            shots=shots,
        )
    )
    said = ""
    try:
        while film.status in ACTIVE:
            if film.message != said:
                said = film.message
                _say(said)
            time.sleep(POLL_SECONDS)
            film = studio.film(film.id)
    finally:
        studio.stop()
    if film.status is not Status.DONE or film.video is None:
        raise StudioError(film.message)
    shutil.copyfile(store.folder(film.id) / film.video, args.output)
    _say(f"Saved {args.output.resolve()}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = _parser().parse_args(argv if argv is not None else sys.argv[1:] or ["serve"])
    settings = Settings.from_env()
    try:
        if args.command == "doctor":
            return _doctor(settings)
        if args.command == "make":
            return _make(args, settings)
        return _serve(args, settings)
    except (StudioError, DirectorError, BadImage, OSError, ValueError) as error:
        sys.stderr.write(f"{error}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
