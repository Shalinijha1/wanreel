# WanReel

Turn an idea into a film of any length. Claude plans the shots, [Wan 2.2](https://github.com/Wan-Video/Wan2.2)
or another open video model renders them, and WanReel cuts them together.

![WanReel with a rendered film: the film strip on top, the video and the shot editor below](docs/screenshot.png)

Video models make one clip of about five seconds at a time and forget everything between clips.
WanReel handles what comes in between:

- **Length.** Ask for ten seconds or two hours. WanReel uses as many shots as that takes and cuts
  the film to the exact length.
- **Planning.** Claude splits your idea into shots, scene by scene when the film is long. It writes
  prompts in the camera and lighting terms Wan was trained on, and repeats each character's
  description in every shot.
- **Chaining.** A shot can start on the last frame of the shot before it, so the action carries on.
- **Retakes.** Change one shot and render it again. Only that shot and the ones chained to it are
  redone, then the film is joined again.
- **Checking.** Claude can look at stills from a finished take, list what went wrong and suggest a
  better prompt.

Claude is optional. Without it, you write the shots yourself, one per line.

## Start

You need Python 3.11 or newer.

```bash
git clone https://github.com/Shalinijha1/wanreel.git
cd wanreel
python -m venv .venv
.venv/bin/pip install -e .        # Windows: .venv\Scripts\pip install -e .
.venv/bin/wanreel                 # Windows: .venv\Scripts\wanreel
```

The app opens at http://127.0.0.1:7862. `wanreel doctor` shows what is ready on your computer.

To let Claude direct, sign in or set a key, then restart WanReel:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

## Film length

Set **Film length** in the app, or use `--length` on the command line. The most is 24 hours.

- With Claude, a film over a minute is outlined first, then planned about a minute at a time. That
  is at least one Claude request for every minute of film. If planning stops halfway, the app keeps
  the shots planned so far, but planning again starts from the beginning.
- Without Claude, your shots are stretched to fill the length. A shot longer than one render is made
  in parts, each starting on the last frame of the part before. The picture slowly drifts over many
  parts, so many shots look better than one very long one.
- Models that only work from text cannot carry on from a frame. They repeat your shots as new takes
  instead, so write more shots for a long film.

Long films take a long time and, on Hugging Face, real money: a ten-minute film is at least 120
renders of five seconds. The button shows how many paid renders you are about to start. If a film
stops halfway, **Render missing shots** goes on from the last finished part.

## Where films are rendered

| Choice | Models | What it needs | Cost | Your prompts and pictures go to |
| --- | --- | --- | --- | --- |
| This computer | Wan 2.2 5B, Wan 2.1 1.3B | NVIDIA card, about 16 GB of memory for 5B drafts or 8 GB for 1.3B | Free | Nobody |
| Hugging Face cloud | Wan 2.2 5B and 14B | `HF_TOKEN` | Charged per render by Hugging Face | Hugging Face and its GPU provider |
| Free online demo | LTX-Video 13B | Nothing, or a free `WANREEL_DEMO_TOKEN` for more | Free, about one shot a day without a token | Lightricks' public demo |
| Storyboard | None, moving title cards | Nothing | Free | Nobody |

The storyboard is not AI video. It shows the order and timing of your shots before you spend GPU
time on them.

When you use Claude, your idea, shots, first-frame picture and any stills you ask it to check go to
Anthropic.

### Rendering on your own graphics card

Install the CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first, then:

```bash
pip install -e ".[local]"
```

The first render downloads the model, about 35 GB for Wan 2.2 5B. Cards with less than 14 GB of
memory are supported by moving the model through the card layer by layer, which is much slower.

## Command line

```bash
wanreel make "A paper boat drifts down a rainy street" "It reaches a calm sea at sunrise" --output boat.mp4
wanreel make "Clouds roll over a mountain" --length 2m --engine storyboard
wanreel make "A paper boat's journey from a rainy street to the sea" --direct --length 5m --engine local --quality final
```

`--direct` hands the idea to Claude. `wanreel make --help` lists every option.

## Settings

| Variable | Default | Use |
| --- | --- | --- |
| `WANREEL_DATA` | `WanReel` in your home folder | Where films are kept |
| `WANREEL_CLAUDE_MODEL` | `claude-opus-5-6` | Which Claude model directs |
| `HF_TOKEN` | not set | Hugging Face cloud. Used for nothing else |
| `WANREEL_DEMO_TOKEN` | not set | More shots a day on the free demo. It is sent to the demo, so make a Hugging Face token with no permissions |
| `WANREEL_HF_PROVIDER` | `auto` | Which Hugging Face provider to use |
| `WANREEL_HOSTS` | not set | Extra host names, separated by commas, when you use `serve --host` |

WanReel has no accounts or passwords. It listens only to your own computer unless you change
`--host`, so do not put it on a public network without a login in front of it.

If Claude's safety filters decline a request, the API may pass it to another Claude model
(`fallbacks="default"`). Claude Opus 5.6 needs an organization that allows 30-day data retention.
Without it, set `WANREEL_CLAUDE_MODEL=claude-opus-5-5`.

## How it fits together

| File | Job |
| --- | --- |
| `director.py`, `prompts.py` | Claude: plans shots, changes them, reviews takes |
| `lengths.py` | Makes shots add up to the film length |
| `parts.py` | Makes shots that are longer than one render |
| `studio.py` | The queue: renders one shot at a time, chains and joins them |
| `engines/` | One file for each place a shot can be rendered |
| `catalog.py` | Sizes, frame rates and frame-count rules for each model |
| `video.py` | Everything that uses ffmpeg |
| `store.py` | Films on disk |
| `app.py`, `static/` | The web API and the page |

To add an engine, write a class with the fields and two methods of `Engine` in `engines/base.py`,
and add it to `build_engines`.

## Tests

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

With the `local` packages installed, the tests also run the real Wan 2.2 5B pipeline with tiny
random weights on the CPU. That covers the code path, not picture quality.

## License and credits

WanReel is under the [Apache License 2.0](LICENSE). It uses Wan through
[diffusers](https://github.com/huggingface/diffusers) and contains no code from the Wan
repository; the model settings and the negative prompt come from it. Each model has its own
license, so check it before you publish or sell what you make. WanReel is not connected to
Alibaba, Lightricks, Hugging Face or Anthropic.
