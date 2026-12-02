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
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import structlog
import torch

from app.engine.models.families.ming_image import encoder
from app.engine.models.families.ming_image import trainer as trainer_module
from app.engine.models.families.ming_image.loader import ENCODER_KEYS
from app.engine.models.families.ming_image.trainer import MingImageTrainer
from tests.engine.families.ming_image._fixtures import (
    TINY_DIT,
    TINY_MLP,
    _assert_both_streams_cached,
    ming_definition,
    projector_state,
    reference_connector,
    reference_llm,
    tiny_tokenizer,
    write_mllm_dir,
    write_mlp_dir,
)
from tests.support.structlog_capture import capture_structlog

TAG = "ming-q256-L1-2-3"  # the tiny projector's layer set
SENTINEL = torch.device("cuda", 7)  # never touched: the parts' .to records it instead of moving


@pytest.fixture(autouse=True)
def _source_hash_memo(tmp_path, monkeypatch):
    """The source-hash memo of these runs lives in the test's own directory."""
    monkeypatch.setattr(trainer_module, "_SOURCE_HASH_MEMO", tmp_path / "source_hashes.json", raising=False)


def _definition():
    # The tiny LLM has 3 layers: select 1, 2, 3 as the tiny projector does.
    return ming_definition(**{
        "te.selected_hidden_states_layers": TINY_MLP["selected_hidden_states_layers"],
    })


def _write_encoder_source(root: Path) -> None:
    """The checkpoint's three encoder folders (tiny weights), as the loader reads them."""
    write_mllm_dir(root / "mllm", reference_llm().state_dict())
    tiny_tokenizer().save_pretrained(root / "mllm")
    reference_connector().save_pretrained(root / "connector")
    write_mlp_dir(root / "mlp", projector_state())


def _load_encoder_source(root: Path) -> dict:
    from transformers import PreTrainedTokenizerFast, Qwen2Model

    from app.engine.models.families.ming_image.encoder import MingCaptionProjector
    from app.engine.models.families.ming_image.vendor.bailing_moe_v2 import BailingMoeV2Encoder

    return {
        "tokenizer": PreTrainedTokenizerFast.from_pretrained(root / "mllm"),
        "text_encoder": BailingMoeV2Encoder.from_pretrained(root / "mllm", torch_dtype=torch.float32),
        "connector": Qwen2Model.from_pretrained(root / "connector", torch_dtype=torch.float32).eval(),
        "caption_projector": MingCaptionProjector.from_pretrained(root / "mlp", torch_dtype=torch.float32),
    }


def _parts(root: Path, with_encoder: bool) -> dict:
    parts = {"vae": torch.nn.Linear(1, 1), "unet": torch.nn.Linear(1, 1)}
    if with_encoder:
        if not root.exists():
            _write_encoder_source(root)
        parts.update(_load_encoder_source(root))
    return parts


CAPTIONS = ["a cat", "a red poster"]


def _trainer(tmp_path: Path, device=torch.device("cpu"), with_encoder: bool = True, **config):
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
    t.text_cache = {}
    t._te_unloaded = False
    t.global_step = 3
    t.max_train_steps = 12
    t._setup_family()
    root = tmp_path / "parts"
    t.components = _parts(root, with_encoder)
    t.loader._root_path = str(root)  # where the loader resolved the checkpoint
    t._assign_components()
    t.inventory = [_item(tmp_path, "ds", f"img{i}.png", c) for i, c in enumerate(CAPTIONS)]
    return t


def _item(tmp_path: Path, dataset: str, image: str, caption: str) -> dict:
    cache_dir = tmp_path / dataset / ".cache" / "ming-image-0.2-design" / "v1" / "latents" / "original" / "1024"
    return {"caption": caption, "path": str(tmp_path / dataset / image), "cache_dir": str(cache_dir)}


def _te_dirs(tmp_path: Path, dataset: str = "ds") -> tuple[Path, Path]:
    """The two stream dirs of the one tag written: the tiny layer set and a weights identity."""
    base = tmp_path / dataset / ".cache" / "ming-image-0.2-design" / "v1" / "embeddings" / "none"
    tags = [p.name for p in (base / "te1").iterdir()]
    assert len(tags) == 1 and tags[0].startswith(TAG + "-w"), tags
    return base / "te1" / tags[0], base / "te2" / tags[0]


EXPECTED_HINTS = 1 + len(CAPTIONS) + 1  # "", the captions, the sample prompt


@pytest.fixture
def encode_spy(monkeypatch):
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
    t = _trainer(tmp_path, with_encoder=False)
    latents = torch.zeros(4, 16, 2, 2)
    out = t.sample_timesteps(4, latents)
    assert out.tolist() == [100.0, 400.0, 600.0, 900.0]
    assert len(seen) == 1
    mode, batch_size, got_latents, progress = seen[0]
    assert (mode, batch_size, progress) == ("logit_normal", 4, 3 / 12)
    assert got_latents is latents


def test_the_trainer_wires_the_drivers_inverted_target(tmp_path):
    """``latents - noise``, the opposite sign of the shared default, on the training path."""
    assert "compute_target" in MingImageTrainer.__dict__
    t = _trainer(tmp_path, with_encoder=False)
    latents, noise = torch.full((1, 16, 2, 2), 3.0), torch.full((1, 16, 2, 2), 1.0)
    assert torch.equal(t.compute_target(latents, noise, torch.tensor([500.0])), latents - noise)


def test_ming_image_latents_go_through_the_shared_latent_manager(tmp_path):
    from app.engine.components.latents import LatentManager
    from app.engine.core.pipeline.pipeline_data import PipelineDataMixin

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
    tiny = {k: v for k, v in TINY_DIT.items() if k != "in_channels"}  # the class's own default
    DiffusionTransformer(**tiny).save_pretrained(tmp_path / "dit")
    reloaded = DiffusionTransformer.from_pretrained(tmp_path / "dit", torch_dtype=torch.bfloat16)
    assert {p.dtype for p in reloaded.parameters()} == {torch.bfloat16}


# --- Caption cache ----------------------------------------------------------------------------


def test_precache_writes_both_streams_and_reads_them_back(tmp_path, encode_spy):
    t = _trainer(tmp_path)
    t._pre_cache_text_embeddings()
    _assert_both_streams_cached(*_te_dirs(tmp_path), EXPECTED_HINTS)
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


def test_a_renamed_or_reordered_image_reuses_the_cache(tmp_path, encode_spy):
    _trainer(tmp_path)._pre_cache_text_embeddings()
    assert len(encode_spy) == EXPECTED_HINTS

    encode_spy.clear()
    second = _trainer(tmp_path)
    second.inventory = [
        _item(tmp_path, "ds", "img1.png", CAPTIONS[1]),
        _item(tmp_path, "ds", "renamed.png", CAPTIONS[0]),
    ]
    second._pre_cache_text_embeddings()
    assert encode_spy == []
    assert set(second.text_cache) == {"", *CAPTIONS, "a poster with the word SALE"}


def test_two_datasets_each_get_their_own_streams(tmp_path, encode_spy):
    from app.engine.components.text_embeddings import TextEmbeddingCache

    t = _trainer(tmp_path)
    t.inventory = [
        _item(tmp_path, "ds_a", "img0.png", "a cat"),
        _item(tmp_path, "ds_b", "img0.png", "a red poster"),
    ]
    t._pre_cache_text_embeddings()
    assert len(encode_spy) == 4  # "", the two captions, the sample prompt: each encoded once
    shared = ("", "a poster with the word SALE")
    for dataset, own, other in (("ds_a", "a cat", "a red poster"), ("ds_b", "a red poster", "a cat")):
        te1, te2 = _te_dirs(tmp_path, dataset)
        _assert_both_streams_cached(te1, te2, 3)
        for caption in (*shared, own):
            assert TextEmbeddingCache.load(caption, str(te1), "ming") is not None, (dataset, caption)
            assert TextEmbeddingCache.load(caption, str(te2), "ming") is not None, (dataset, caption)
        assert TextEmbeddingCache.load(other, str(te1), "ming") is None, dataset


def _tag(t) -> str:
    """The stream directory name the trainer would read and write."""
    return Path(t._te_dirs(str(Path("base")))[0]).name


def test_a_one_value_weight_edit_changes_the_cache_tag(tmp_path):
    from safetensors.torch import load_file, save_file

    tag = _tag(_trainer(tmp_path))
    shard = tmp_path / "parts" / "mlp" / "model.safetensors"
    state = load_file(str(shard))
    state["query_tokens_dict.16x16"][0, 1] += 1.0  # one value of one row: no sampling stride hits it
    save_file(state, str(shard))
    assert _tag(_trainer(tmp_path)) != tag


def test_a_tokenizer_change_with_the_same_vocab_changes_the_cache_tag(tmp_path):
    import json

    first = _trainer(tmp_path)
    tag, vocab = _tag(first), first.driver.tokenizer.get_vocab()
    path = tmp_path / "parts" / "mllm" / "tokenizer.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["normalizer"] = {"type": "Lowercase"}  # other token ids for "SALE", the same vocabulary
    path.write_text(json.dumps(data), encoding="utf-8")
    second = _trainer(tmp_path)
    assert second.driver.tokenizer.get_vocab() == vocab
    assert _tag(second) != tag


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
    encoder_device = trainer_module.encoder_device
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
    _assert_both_streams_cached(*_te_dirs(tmp_path), EXPECTED_HINTS)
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
    _assert_both_streams_cached(*_te_dirs(tmp_path), EXPECTED_HINTS)


@pytest.fixture
def quantize_spy(monkeypatch):
    """TE quantization made available on any host; the backend's quantize (which moves the whole
    unquantized module to the training device first) records each call instead."""
    from app.engine.factories.quantization import QuantizationFactory

    calls: list[str] = []
    available = {"int8", "fp8"}

    def validate_and_fallback(scheme, backend):
        if scheme in available:
            return backend, scheme
        return (backend, "int8") if "int8" in available else ("auto", "none")

    monkeypatch.setattr(QuantizationFactory, "validate_and_fallback", staticmethod(validate_and_fallback))

    def quantize(module, scheme, backend_name=None, **kwargs):
        calls.append(scheme)
        return module

    monkeypatch.setattr(QuantizationFactory, "quantize", staticmethod(quantize))
    return SimpleNamespace(calls=calls, available=available)


QUANTIZED = {"te_quantization": "int8", "te_quantization_backend": "torchao", "store_quantized_version": False}


def test_te_phase_with_quantization_keeps_the_encoder_on_cpu_when_it_does_not_fit(
    tmp_path, monkeypatch, run_trainer_module, encode_spy, quantize_spy,
):
    t = _trainer(tmp_path, device=SENTINEL, **QUANTIZED)
    moves = _drive_te_phase(run_trainer_module, t, monkeypatch, free_mb=0.0)
    assert quantize_spy.calls == []  # quantizing would put the whole encoder on the card first
    assert not [m for m in moves if m[1] == SENTINEL], moves
    assert encode_spy and all(c["llm_device"].type == "cpu" for c in encode_spy)
    # Unquantized streams are stored as such, never under the skipped int8 key.
    _assert_both_streams_cached(*_te_dirs(tmp_path), EXPECTED_HINTS)
    int8 = tmp_path / "ds" / ".cache" / "ming-image-0.2-design" / "v1" / "embeddings" / "int8"
    assert not int8.exists()


def test_te_phase_with_quantization_and_a_complete_cache_never_touches_the_encoder(
    tmp_path, monkeypatch, run_trainer_module, encode_spy, quantize_spy,
):
    _trainer(tmp_path, **QUANTIZED)._pre_cache_text_embeddings()  # the int8 streams, on disk
    encode_spy.clear()
    t = _trainer(tmp_path, device=SENTINEL, **QUANTIZED)
    moves = _drive_te_phase(run_trainer_module, t, monkeypatch, free_mb=1e6)
    assert quantize_spy.calls == []
    assert not [m for m in moves if m[1] == SENTINEL], moves
    assert encode_spy == []


def test_te_phase_with_quantization_quantizes_when_the_encoder_fits(
    tmp_path, monkeypatch, run_trainer_module, encode_spy, quantize_spy,
):
    t = _trainer(tmp_path, device=SENTINEL, **QUANTIZED)
    _drive_te_phase(run_trainer_module, t, monkeypatch, free_mb=1e6)
    assert quantize_spy.calls == ["int8"] * len(ENCODER_KEYS)


def test_a_stored_quantized_encoder_is_rebuilt_when_its_source_files_change(
    tmp_path, monkeypatch, run_trainer_module, encode_spy, quantize_spy,
):
    """store_quantized_version: an unchanged source reuses the stored quantized parts; a replaced
    mllm shard and mlp file rebuild them, and the caption cache tag moves with the source."""
    from safetensors.torch import load_file, save_file

    from app.engine.factories.quantization import QuantizationFactory

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # stored entries load on the CPU
    monkeypatch.setattr(QuantizationFactory, "_get_cache_root", staticmethod(lambda: str(tmp_path / "quantized")))
    stored = {**QUANTIZED, "store_quantized_version": True}

    def run(dataset: str) -> str:
        t = _trainer(tmp_path, device=SENTINEL, **stored)
        t.inventory = [_item(tmp_path, dataset, f"img{i}.png", c) for i, c in enumerate(CAPTIONS)]
        _drive_te_phase(run_trainer_module, t, monkeypatch, free_mb=1e6)
        return _tag(t)

    first_tag = run("ds1")
    assert quantize_spy.calls == ["int8"] * len(ENCODER_KEYS)  # built and stored
    quantize_spy.calls.clear()
    assert run("ds2") == first_tag
    assert quantize_spy.calls == []  # the same source: the stored parts are reused

    for shard in sorted((tmp_path / "parts" / "mllm").glob("model-*.safetensors"))[:1]:
        state = load_file(str(shard))
        name = next(iter(state))
        state[name] = state[name] + 1.0
        save_file(state, str(shard))
    mlp = tmp_path / "parts" / "mlp" / "model.safetensors"
    state = load_file(str(mlp))
    state["proj_in.bias"] = state["proj_in.bias"] + 1.0
    save_file(state, str(mlp))

    assert run("ds3") != first_tag
    assert quantize_spy.calls == ["int8"] * len(ENCODER_KEYS)  # rebuilt, never the stored parts


def _embeddings(tmp_path: Path, quant: str) -> Path:
    return tmp_path / "ds" / ".cache" / "ming-image-0.2-design" / "v1" / "embeddings" / quant


def test_a_quantization_fallback_keys_the_cache_by_the_scheme_that_ran(
    tmp_path, monkeypatch, run_trainer_module, encode_spy, quantize_spy,
):
    """Requested fp8 falls back to int8: the streams are quantized, stored and read as int8. Once
    fp8 is available, nothing of the int8 cache is reused or mixed in."""
    quantize_spy.available.discard("fp8")
    t = _trainer(tmp_path, device=SENTINEL, **{**QUANTIZED, "te_quantization": "fp8"})
    _drive_te_phase(run_trainer_module, t, monkeypatch, free_mb=1e6)
    assert set(quantize_spy.calls) == {"int8"}
    assert not _embeddings(tmp_path, "fp8").exists()
    int8_files = sorted(p.name for p in _embeddings(tmp_path, "int8").rglob("*.safetensors"))
    assert len(int8_files) == 2 * EXPECTED_HINTS

    # A partial fp8 cache: one caption already there; the rest must be encoded, not read from int8.
    quantize_spy.available.add("fp8")
    quantize_spy.calls.clear()
    encode_spy.clear()
    partial = _trainer(tmp_path, **{**QUANTIZED, "te_quantization": "fp8"})
    partial.inventory = partial.inventory[:1]
    partial._pre_cache_text_embeddings()
    encode_spy.clear()
    full = _trainer(tmp_path, device=SENTINEL, **{**QUANTIZED, "te_quantization": "fp8"})
    _drive_te_phase(run_trainer_module, full, monkeypatch, free_mb=1e6)
    assert set(quantize_spy.calls) == {"fp8"}
    assert [c["caption"] for c in encode_spy] == [CAPTIONS[1]]  # only the one fp8 lacks
    assert sorted(p.name for p in _embeddings(tmp_path, "int8").rglob("*.safetensors")) == int8_files


def test_te_phase_never_moves_the_encoder_when_every_caption_is_on_disk(
    tmp_path, monkeypatch, run_trainer_module, encode_spy,
):
    _trainer(tmp_path)._pre_cache_text_embeddings()
    encode_spy.clear()
    t = _trainer(tmp_path, device=SENTINEL)
    with capture_structlog() as logs:
        moves = _drive_te_phase(run_trainer_module, t, monkeypatch, free_mb=1e6)
    assert not [m for m in moves if m[1] == SENTINEL], moves
    assert encode_spy == []
    assert len(t.text_cache) == EXPECTED_HINTS
    assert [e["event"] for e in logs].count("encoder_part_not_moved") == len(ENCODER_KEYS)
