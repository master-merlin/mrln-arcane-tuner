"""The Ming-Image trainer: shared factories, the two-stream caption cache, the encoder's placement
and unload, through the real TE phase of ``run_async_trainer``.

Every encoder part is a tiny real module (``_fixtures.py``); no weights, no GPU. The training
device in the placement tests is a sentinel the parts' ``.to`` records instead of moving to.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import structlog
import torch
import yaml

from app.engine.core.definitions import ModelDefinition
from tests.engine.families.ming_image._fixtures import (
    TINY_MLP,
    projector_state,
    reference_connector,
    reference_llm,
    tiny_tokenizer,
    write_mllm_dir,
    write_mlp_dir,
)
from tests.support.structlog_capture import capture_structlog

DEFINITION = (
    Path(__file__).resolve().parents[4]
    / "app" / "engine" / "models" / "families" / "ming_image" / "definitions" / "design_0_2.yaml"
)
TAG = "ming-q256-L1-2-3"  # the tiny projector's layer set
ENCODER_KEYS = ("text_encoder", "connector", "caption_projector")
SENTINEL = torch.device("cuda", 7)  # never touched: the parts' .to records it instead of moving


def _definition() -> ModelDefinition:
    data = yaml.safe_load(DEFINITION.read_text(encoding="utf-8"))
    # The tiny LLM has 3 layers: select 1, 2, 3 as the tiny projector does.
    data["architecture_params"]["te.selected_hidden_states_layers"] = TINY_MLP[
        "selected_hidden_states_layers"
    ]
    return ModelDefinition(**data)


def _parts(tmp_path: Path) -> dict:
    from transformers import Qwen2Model

    from app.engine.models.families.ming_image.encoder import MingCaptionProjector
    from app.engine.models.families.ming_image.vendor.bailing_moe_v2 import BailingMoeV2Encoder

    llm = BailingMoeV2Encoder.from_pretrained(
        write_mllm_dir(tmp_path / "parts" / "mllm", reference_llm().state_dict()),
        torch_dtype=torch.float32,
    )
    connector_lm = reference_connector()
    connector = Qwen2Model(connector_lm.config).eval()
    connector.load_state_dict(connector_lm.model.state_dict())
    projector = MingCaptionProjector.from_pretrained(
        write_mlp_dir(tmp_path / "parts" / "mlp", projector_state()), torch_dtype=torch.float32,
    )
    return {
        "tokenizer": tiny_tokenizer(), "text_encoder": llm, "connector": connector,
        "caption_projector": projector, "vae": torch.nn.Linear(1, 1), "unet": torch.nn.Linear(1, 1),
    }


CAPTIONS = ["a cat", "a red poster"]


def _trainer(tmp_path: Path, device=torch.device("cpu"), **config):
    from app.engine.models.families.ming_image.trainer import MingImageTrainer

    t = object.__new__(MingImageTrainer)
    t.definition = _definition()
    t.config = {
        "cache_text_embeddings": True,
        "unload_text_encoder": False,
        "sample_prompts": [{"prompt": "a poster with the word SALE"}],
        "timestep_sampling": "logit_normal",
        **config,
    }
    t.device = device
    t.logger = structlog.get_logger("ming-test")
    t.components = _parts(tmp_path)
    t.text_cache = {}
    t._te_unloaded = False
    t.global_step = 3
    t.max_train_steps = 12
    t._setup_family()
    t._assign_components()
    cache_dir = tmp_path / "ds" / ".cache" / "ming-image-0.2-design" / "v1" / "latents" / "original" / "1024"
    t.inventory = [
        {"caption": c, "path": str(tmp_path / "ds" / f"img{i}.png"), "cache_dir": str(cache_dir)}
        for i, c in enumerate(CAPTIONS)
    ]
    return t


def _te_dirs(tmp_path: Path) -> tuple[Path, Path]:
    base = tmp_path / "ds" / ".cache" / "ming-image-0.2-design" / "v1" / "embeddings" / "none"
    return base / "te1" / TAG, base / "te2" / TAG


EXPECTED_HINTS = 1 + len(CAPTIONS) + 1  # "", the captions, the sample prompt


@pytest.fixture
def encode_spy(monkeypatch):
    from app.engine.models.families.ming_image import encoder

    calls: list[dict] = []
    real = encoder.encode_caption

    def spy(caption, *, tokenizer, llm, connector, projector):
        calls.append({"caption": caption, "llm_device": next(llm.parameters()).device})
        return real(caption, tokenizer=tokenizer, llm=llm, connector=connector, projector=projector)

    monkeypatch.setattr(encoder, "encode_caption", spy)
    return calls


# --- Shared factories -------------------------------------------------------------------------


def test_ming_image_uses_shared_timestep_factory(tmp_path, monkeypatch):
    from app.engine.strategies.timestep_sampling import TimestepSampler

    seen = []

    def recorder(mode, batch_size, device, config, *, latents=None, progress=None):
        seen.append((mode, batch_size, latents, progress))
        return torch.tensor([100.0, 400.0, 600.0, 900.0])

    monkeypatch.setattr(TimestepSampler, "sample_scaled", staticmethod(recorder))
    t = _trainer(tmp_path)
    latents = torch.zeros(4, 16, 2, 2)
    out = t.sample_timesteps(4, latents)
    assert out.tolist() == [100.0, 400.0, 600.0, 900.0]
    assert len(seen) == 1
    mode, batch_size, got_latents, progress = seen[0]
    assert (mode, batch_size, progress) == ("logit_normal", 4, 3 / 12)
    assert got_latents is latents


def test_ming_image_latents_go_through_the_shared_latent_manager(tmp_path):
    from app.engine.components.latents import LatentManager
    from app.engine.core.pipeline.pipeline_data import PipelineDataMixin
    from app.engine.models.families.ming_image.trainer import MingImageTrainer

    # The trainer never builds its own: prepare_data's shared LatentManager is the one it uses.
    for name in ("prepare_data", "_configure_managers", "_pre_cache_latents", "latent_manager"):
        assert name not in MingImageTrainer.__dict__, name
    assert MingImageTrainer.prepare_data is PipelineDataMixin.prepare_data
    manager = LatentManager(
        torch.nn.Linear(1, 1), device="cpu", arch_params=_definition().architecture_params,
    )
    assert manager._vae_input_channels == 4
    assert manager._latent_sampling == "mode"
    assert manager.scaling_factor == 8.0064


def test_ming_image_kept_dtypes_survive_resume(tmp_path):
    """The vendored class declares no fp32-kept modules; a bf16 load keeps every weight bf16,
    the time and caption embedders included (upstream lists them only for layerwise casting)."""
    from app.engine.models.families.ming_image.vendor import DiffusionTransformer

    assert not DiffusionTransformer._keep_in_fp32_modules
    assert DiffusionTransformer._skip_layerwise_casting_patterns == ["t_embedder", "cap_embedder"]
    tiny = {
        "dim": 32, "n_layers": 2, "n_refiner_layers": 1, "n_heads": 2, "n_kv_heads": 2,
        "cap_feat_dim": 24, "axes_dims": [4, 6, 6], "axes_lens": [64, 32, 32],
        "alignment_padding_mode": "zero_masked", "multi_frame_output": False,
    }
    DiffusionTransformer(**tiny).save_pretrained(tmp_path / "dit")
    reloaded = DiffusionTransformer.from_pretrained(tmp_path / "dit", torch_dtype=torch.bfloat16)
    assert {p.dtype for p in reloaded.parameters()} == {torch.bfloat16}


# --- Caption cache ----------------------------------------------------------------------------


def test_precache_writes_both_streams_and_reads_them_back(tmp_path, encode_spy):
    t = _trainer(tmp_path)
    t._pre_cache_text_embeddings()
    te1, te2 = _te_dirs(tmp_path)
    assert len(list(te1.glob("*.safetensors"))) == EXPECTED_HINTS
    assert len(list(te2.glob("*.safetensors"))) == EXPECTED_HINTS
    assert len(encode_spy) == EXPECTED_HINTS
    query, direct = t.text_cache["a cat"]
    assert query.shape == (256, TINY_MLP["diffusion_c_input_dim"])
    assert direct.shape[1] == TINY_MLP["diffusion_inner_dim"]

    encode_spy.clear()
    second = _trainer(tmp_path)
    second._pre_cache_text_embeddings()
    assert encode_spy == []
    for caption in ("", *CAPTIONS):
        for a, b in zip(second.text_cache[caption], t.text_cache[caption]):
            assert torch.equal(a, b)
    cond = second.encode_text(["a cat", ""], torch.float32)
    assert torch.equal(cond.query[0], query) and torch.equal(cond.direct[0], direct)


def test_encoder_is_unloaded_after_precache(tmp_path):
    t = _trainer(tmp_path, unload_text_encoder=False)
    t._pre_cache_text_embeddings()
    t._offload_text_encoders()
    for key in (*ENCODER_KEYS, "tokenizer"):
        assert key not in t.components, key
        assert getattr(t.driver, key) is None, key
    assert t.driver.get_text_encoders() == {}
    assert t.text_encoder is None and t.tokenizer is None


def test_cache_miss_after_unload_names_the_caption(tmp_path):
    t = _trainer(tmp_path)
    t._pre_cache_text_embeddings()
    t._offload_text_encoders()
    with pytest.raises(RuntimeError, match="a dog never cached"):
        t.encode_text(["a cat", "a dog never cached"], torch.float32)


def test_cache_off_is_refused_by_name(tmp_path):
    with pytest.raises(ValueError, match="cache_text_embeddings"):
        _trainer(tmp_path, cache_text_embeddings=False)


# --- Encoder placement ------------------------------------------------------------------------


def test_encoder_device_rule():
    from app.engine.models.families.ming_image.trainer import encoder_device

    device = torch.device("cuda", 0)
    assert encoder_device(free_mb=35200, need_mb=32000, device=device) == device
    with capture_structlog() as logs:
        assert encoder_device(free_mb=35199, need_mb=32000, device=device) == torch.device("cpu")
    kept = [e for e in logs if e["event"] == "encoder_kept_on_cpu"]
    assert len(kept) == 1
    assert kept[0]["log_level"] == "warning"
    assert (kept[0]["free_mb"], kept[0]["need_mb"]) == (35199, 32000)


@pytest.fixture
def run_trainer_module(monkeypatch):
    """``run_trainer`` imported in-process without its process-wide setup (logging, HF auth),
    and its way-out helpers (which rebind this process's log streams) made inert."""
    saved_env = dict(os.environ)
    with (
        patch("app.core.logger.setup_logging"),
        patch("app.core.hf_auth.apply_hf_auth"),
        patch("app.engine.utils.model_override_manager.ModelOverrideManager.get_all"),
    ):
        module = sys.modules.get("run_trainer") or importlib.import_module("run_trainer")
    os.environ.clear()
    os.environ.update(saved_env)
    monkeypatch.setattr(module, "_begin_way_out", lambda: None)
    monkeypatch.setattr(module, "_note", lambda _text: None)
    return module


class _EndOfTePhase(Exception):
    pass


def _drive_te_phase(module, trainer, monkeypatch, free_mb: float) -> list[tuple[str, object]]:
    """Run the real ``run_async_trainer`` up to its VAE move, which ends the run."""
    from app.engine.models.families.ming_image import trainer as trainer_module

    monkeypatch.setattr(trainer_module, "_free_vram_mb", lambda _device: free_mb)
    moves: list[tuple[str, object]] = []
    for key in ENCODER_KEYS:
        part = trainer.components[key]
        real_to = part.to

        def recording_to(*args, _key=key, _real=real_to, _part=part, **kwargs):
            target = args[0] if args else kwargs.get("device")
            moves.append((_key, target))
            if isinstance(target, torch.device) and target == SENTINEL:
                return _part  # recorded, never moved: there is no card here
            return _real(*args, **kwargs)

        part.to = recording_to

    async def nothing():
        return None

    trainer.setup = nothing
    trainer.load_model = nothing
    trainer.prepare_data = nothing
    real_move = trainer._move_component_to_gpu

    def move(*names):
        if "vae" in names:
            raise _EndOfTePhase()
        return real_move(*names)

    trainer._move_component_to_gpu = move
    with pytest.raises(_EndOfTePhase):
        asyncio.run(module.run_async_trainer(trainer))
    return moves


def test_te_phase_keeps_the_encoder_on_cpu_when_it_does_not_fit(
    tmp_path, monkeypatch, run_trainer_module, encode_spy,
):
    t = _trainer(tmp_path, device=SENTINEL)
    with capture_structlog() as logs:
        moves = _drive_te_phase(run_trainer_module, t, monkeypatch, free_mb=0.0)
    assert moves and not [m for m in moves if m[1] == SENTINEL], moves
    assert encode_spy and all(c["llm_device"].type == "cpu" for c in encode_spy)
    te1, te2 = _te_dirs(tmp_path)
    assert len(list(te1.glob("*.safetensors"))) == EXPECTED_HINTS
    assert len(list(te2.glob("*.safetensors"))) == EXPECTED_HINTS
    for key in ENCODER_KEYS:
        assert key not in t.components and getattr(t.driver, key) is None
    assert [e["event"] for e in logs].count("encoder_kept_on_cpu") == 1


def test_te_phase_moves_all_three_parts_when_they_fit(
    tmp_path, monkeypatch, run_trainer_module, encode_spy,
):
    t = _trainer(tmp_path, device=SENTINEL)
    moves = _drive_te_phase(run_trainer_module, t, monkeypatch, free_mb=1e6)
    to_device = [key for key, target in moves if target == SENTINEL]
    assert to_device == list(ENCODER_KEYS)
    te1, te2 = _te_dirs(tmp_path)
    assert len(list(te1.glob("*.safetensors"))) == EXPECTED_HINTS
    assert len(list(te2.glob("*.safetensors"))) == EXPECTED_HINTS
