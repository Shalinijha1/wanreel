"""Runs the real diffusers Wan 2.2 5B pipeline, shrunk to random weights that fit any CPU.

The pictures are noise. What this proves is that the engine loads, conditions on text and a
first frame, reports progress, stops on request and writes a playable clip.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

import pytest
from helpers import png_bytes, spec

from wanreel import video
from wanreel.catalog import WAN_5B, ModelSpec
from wanreel.engines.base import Cancelled, EngineError, RenderJob
from wanreel.engines.local import LocalWanEngine

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

pytestmark = pytest.mark.model


def tiny_tokenizer() -> object:
    words = {"<pad>": 0, "</s>": 1, "<unk>": 2, "a": 3, "paper": 4, "boat": 5}
    core = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token="<unk>"))
    core.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )


def tiny_wan_22(folder: Path) -> None:
    """The same layout as Wan2.2-TI2V-5B: 48 latent channels and 4x16x16 compression."""
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLWan(
        base_dim=3,
        z_dim=48,
        in_channels=12,
        out_channels=12,
        is_residual=True,
        patch_size=2,
        latents_mean=[0.0] * 48,
        latents_std=[1.0] * 48,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        scale_factor_spatial=16,
        scale_factor_temporal=4,
        temperal_downsample=[False, True, True],
    )
    transformer = diffusers.WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=12,
        in_channels=48,
        out_channels=48,
        text_dim=32,
        freq_dim=256,
        ffn_dim=32,
        num_layers=2,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        rope_max_seq_len=32,
    )
    text = transformers.UMT5Config(
        vocab_size=16, d_model=32, d_kv=8, d_ff=37, num_layers=1, num_heads=4
    )
    diffusers.WanPipeline(
        tokenizer=tiny_tokenizer(),
        text_encoder=transformers.UMT5EncoderModel(text).eval(),
        vae=vae,
        scheduler=diffusers.UniPCMultistepScheduler(
            prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0
        ),
        transformer=transformer,
        transformer_2=None,
        expand_timesteps=True,
    ).save_pretrained(folder)


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> ModelSpec:
    folder = tmp_path_factory.mktemp("tiny-wan")
    tiny_wan_22(folder)
    return replace(WAN_5B, repo=str(folder))


@pytest.fixture(scope="module")
def engine() -> LocalWanEngine:
    return LocalWanEngine(device="cpu")


def job(model: ModelSpec, tmp_path: Path, image: Path | None = None) -> RenderJob:
    return RenderJob(
        model=model,
        prompt="a paper boat",
        width=64,
        height=32,
        frames=9,
        steps=2,
        seed=1,
        output=tmp_path / "out.mp4",
        image=image,
    )


@pytest.mark.parametrize("from_picture", [False, True])
def test_wan_renders_from_text_and_from_a_picture(
    model: ModelSpec, engine: LocalWanEngine, tmp_path: Path, from_picture: bool
) -> None:
    image = tmp_path / "first.png"
    image.write_bytes(png_bytes(size=(64, 32)))
    seen: list[tuple[float | None, str]] = []
    task = job(model, tmp_path, image if from_picture else None)
    engine.render(task, lambda *update: seen.append(update), threading.Event())
    assert video.duration(task.output) == pytest.approx(9 / model.fps, abs=0.05)
    assert seen[-1] == (pytest.approx(2 / 3), "Decoding")


def test_wan_stops_between_steps(model: ModelSpec, engine: LocalWanEngine, tmp_path: Path) -> None:
    cancel = threading.Event()

    def stop_after_the_first_step(fraction: float | None, _message: str) -> None:
        if fraction:
            cancel.set()

    with pytest.raises(Cancelled):
        engine.render(job(model, tmp_path), stop_after_the_first_step, cancel)
    assert not (tmp_path / "out.mp4").exists()


def test_a_model_that_cannot_be_loaded_is_explained(tmp_path: Path) -> None:
    missing = spec(repo=str(tmp_path / "missing"))
    with pytest.raises(EngineError, match="Could not load"):
        LocalWanEngine(device="cpu").render(
            job(missing, tmp_path), lambda *_: None, threading.Event()
        )


def test_the_engine_needs_a_graphics_card(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert "NVIDIA" in LocalWanEngine().availability().detail
    assert LocalWanEngine(device="cpu").availability().ready
