"""A quantized text encoder's input embedding is charged at the encoder's loaded precision.

The input embedding (``vocab_size × hidden_size``) is no Linear, so no quantization backend
converts it: it stays at the bytes per parameter the encoder was loaded at, whatever its class.
On a large-vocabulary encoder (Qwen3, Qwen3.5, Gemma) that is hundreds of MB the caching peak
undercounted when it charged the whole encoder at the quantized size. An encoder whose config
states no vocabulary or width cannot be priced quantized: it is budgeted at its loaded size, and
the report says so.
"""

from __future__ import annotations

import copy
import importlib
import re

import pytest

from app.engine.utils.vram_estimator import (
    _QUANT_BITS,
    TextEncoderConfigIncomplete,
    VRAMEstimator,
    _get_te_params,
    _te_unquantized_params,
    quantized_te_mb,
)
from tests.test_vram_estimator_te_kept_modules import _FAMILIES, _definition
from tests.test_vram_estimator_te_kept_modules import _caching_peak as _peak

MIB = 1024 * 1024
SCHEMES = ("nvfp4", "fp8", "nf4", "int4", "int5", "int6", "int7", "int8")
_REFUSAL = "Text encoder config '{prefix}' states no {missing} — the quantized encoder is budgeted at its loaded size."


def _report(defn, config: dict):
    return VRAMEstimator.estimate(defn, config, check_fit=False)


def _te_warnings(report) -> list[str]:
    """The refusal lines only: the host GPU's fp8 / nvfp4 compatibility lines are left alone."""
    return [w for w in report.warnings if w.startswith("Text encoder config")]


def _te_row(defn, scheme: str) -> float:
    """The encoder's MB in the caching peak, with the rest taken from the ``none`` peak."""
    full_mb = float(defn.model_size_mb["text_encoder"])
    rest = _peak(defn, "none") - full_mb
    return _peak(defn, scheme) - rest


def _old_row(defn, scheme_bits: int) -> float:
    return float(defn.model_size_mb["text_encoder"]) * (scheme_bits / 8) / 2


def test_an_int8_qwen3_keeps_its_embedding_at_bf16():
    defn = _definition("zimage/definitions/base.yaml")
    arch = defn.architecture_params
    assert arch["te.vocab_size"] * arch["te.hidden_size"] == 388_956_160
    assert 388_956_160 * 2 / MIB == 741.875
    assert defn.model_size_mb["text_encoder"] == 8050.0
    assert _te_row(defn, "int8") == pytest.approx(4395.9375, abs=1e-6)
    assert _te_row(defn, "int8") - _old_row(defn, 8) == pytest.approx(370.9375, abs=1e-6)


def test_an_nf4_qwen3_keeps_its_embedding_at_bf16():
    defn = _definition("zimage/definitions/base.yaml")
    assert _te_row(defn, "nf4") == pytest.approx(2568.90625, abs=1e-6)


def test_a_nested_text_config_is_read():
    defn = _definition("moss_image/definitions/base.yaml")
    arch = defn.architecture_params
    assert "te.vocab_size" not in arch and "te.hidden_size" not in arch
    assert arch["te.text_config"]["vocab_size"] * arch["te.text_config"]["hidden_size"] == 1_017_118_720
    assert 1_017_118_720 * 2 / MIB == 1940.0
    assert defn.model_size_mb["text_encoder"] == 16785
    assert _te_row(defn, "int8") == pytest.approx(9362.5, abs=1e-6)
    assert _te_row(defn, "int8") - _old_row(defn, 8) == pytest.approx(970.0, abs=1e-6)


def test_a_gemma2_keeps_its_embedding_at_bf16():
    defn = _definition("lumina2/definitions/lumina_image_2.yaml")
    arch = defn.architecture_params
    assert arch["te.vocab_size"] * arch["te.hidden_size"] == 589_824_000
    assert defn.model_size_mb["text_encoder"] == 10457.4
    assert _te_row(defn, "int8") == pytest.approx(5791.2, abs=1e-6)
    assert _te_row(defn, "int8") - _old_row(defn, 8) == pytest.approx(562.5, abs=1e-6)


def test_width_and_vocabulary_may_sit_at_different_levels():
    defn = _definition("flux2/definitions/dev.yaml")
    arch = defn.architecture_params
    assert arch["te.hidden_size"] == 5120
    assert "te.vocab_size" not in arch
    assert arch["te.text_config"]["vocab_size"] == 131_072
    assert defn.detected_precision["text_encoder"] == "torch.float16"
    assert _te_row(defn, "int8") == pytest.approx((48000.0 - 1280.0) * 0.5 + 1280.0, abs=1e-6)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_config_without_vocabulary_is_refused_the_quantized_price(scheme):
    defn = _definition("krea2/definitions/krea2_turbo.yaml")
    report = _report(defn, {"te_quantization": scheme})
    assert report.caching_peak_mb == _peak(defn, "none")
    assert _te_warnings(report) == [_REFUSAL.format(prefix="te", missing="vocab_size")]


def test_a_second_encoder_without_vocabulary_refuses_the_whole_row():
    defn = _definition("hunyuan_video15/definitions/hv15_480p_t2v.yaml")
    arch = defn.architecture_params
    assert "te.vocab_size" not in arch and "te2.vocab_size" not in arch
    assert arch["te.hidden_size"] == 3584
    defn.architecture_params = {**arch, "te.vocab_size": 152_064}
    report = _report(defn, {"te_quantization": "int8"})
    assert report.caching_peak_mb == _peak(defn, "none")
    assert _te_warnings(report) == [_REFUSAL.format(prefix="te2", missing="vocab_size")]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.5, 1.5, -3, 0])
@pytest.mark.parametrize("field", ["vocab_size", "d_model"])
def test_a_malformed_dimension_is_refused_like_a_missing_one(field, bad):
    defn = _definition("wan21/definitions/wan21_t2v_14b.yaml")
    defn.architecture_params = {**defn.architecture_params, f"te.{field}": bad}
    report = _report(defn, {"te_quantization": "int8"})
    assert report.caching_peak_mb == _peak(defn, "none")
    missing = "vocab_size" if field == "vocab_size" else "hidden_size"
    assert _te_warnings(report) == [_REFUSAL.format(prefix="te", missing=missing)]


def test_the_first_encoder_without_vocabulary_is_the_one_named():
    defn = _definition("hunyuan_video15/definitions/hv15_480p_t2v.yaml")
    report = _report(defn, {"te_quantization": "int8"})
    assert report.caching_peak_mb == _peak(defn, "none")
    assert _te_warnings(report) == [_REFUSAL.format(prefix="te", missing="vocab_size")]


def test_a_definition_with_no_encoder_config_is_refused():
    defn = _definition("flux2/definitions/klein_4b.yaml")
    assert defn.model_size_mb["text_encoder"] == 8050
    assert not any(key.startswith("te") and "." in key for key in defn.architecture_params)
    report = _report(defn, {"te_quantization": "int8"})
    assert report.caching_peak_mb == _peak(defn, "none")
    assert _te_warnings(report) == [_REFUSAL.format(prefix="te", missing="vocab_size")]


def test_a_family_without_a_text_encoder_is_unchanged_and_silent():
    defn = _definition("hidream_o1/definitions/hidream_o1_image.yaml")
    report = _report(defn, {"te_quantization": "int8"})
    assert report.caching_peak_mb == _peak(defn, "none")
    assert _te_warnings(report) == []


def test_a_trained_text_encoder_is_not_priced_quantized():
    defn = _definition("zimage/definitions/base.yaml")
    trained = _report(defn, {"te_quantization": "int8", "train_text_encoder": True})
    assert trained.caching_peak_mb == _report(defn, {"train_text_encoder": True}).caching_peak_mb
    assert trained.caching_peak_mb == _peak(defn, "none")


def test_the_embedding_never_exceeds_the_encoder():
    assert quantized_te_mb(100.0, 10**12, 2, "int8") == 100.0


@pytest.mark.parametrize("scheme", ["none", "bf16"])
def test_unquantized_schemes_return_the_full_size(scheme):
    assert quantized_te_mb(8050.0, 388_956_160, 2, scheme) == 8050.0


# ── Every registered definition ──────────────────────────────────────────
# The oracle below reads the dims itself, with its own T5 ``wo`` arithmetic: it never calls the
# estimator's reader, so a gap in that reader shows up as a mismatch here.

#: Definition id → why its YAML states no vocabulary or width for some text encoder. An entry
#: leaves the list the day its config is filled (the refusal test then fails).
_INCOMPLETE_REASONS: dict[str, str] = {
    "boogu-image-base": "te.* states hidden_size but no vocab_size (no text_config harvested)",
    "boogu-image-edit": "te.* states hidden_size but no vocab_size (no text_config harvested)",
    "boogu-image-turbo": "te.* states hidden_size but no vocab_size (no text_config harvested)",
    "flux1-schnell": "te.* states the CLIP/T5 token lengths only, no dims for either encoder",
    "flux2-klein-base-4b": "no te.* key: the checkpoint was never introspected",
    "hv15-480p-i2v": "te (Qwen2.5-VL text) and te2 (ByT5) state width only, no vocab_size",
    "hv15-480p-t2v": "te (Qwen2.5-VL text) and te2 (ByT5) state width only, no vocab_size",
    "k5-t2v-lite-sft-5s": "te and te2 state hidden_size only, no vocab_size",
    "krea2-turbo": "te.* states the class and layer selection only, no dims",
    "longcat-image-base": "te.* states hidden_size but no vocab_size",
    "ming-image-0.2-design": "te.* states the projector's layer set and widths only; the encoder is a vendored port",
    "moss-image-sft": "te.* states loader keys only, no dims",
    "wan2.1-t2v-1.3b": "te.* states loader keys only, no dims",
    "wan2.2-i2v-a14b": "te.* states loader keys only, no dims",
}

_NO_ENCODER = {"hidream_o1_image"}

#: (family, prefix) → (class, config sub-key, config class) wherever the family's loader builds
#: another class, or from another config, than the YAML names. A class path with dots is
#: imported from its module; ``None`` means the YAML's own.
_LOADED_AS: dict[tuple[str, str], tuple[str, str | None, str | None]] = {
    # kandinsky5/loader.py:65 builds transformers.CLIPTextModel from the checkpoint's text tower;
    # the YAML names the dual-tower CLIPModel, whose text dims sit under te2.text_config.
    ("kandinsky5", "te2"): ("CLIPTextModel", "text_config", None),
    # ideogram4/loader.py:82 builds Qwen3VLForConditionalGeneration (the YAML names Qwen3VLModel).
    ("ideogram4", "te"): ("Qwen3VLForConditionalGeneration", None, None),
    # prx/loader.py:47-48: T5GemmaEncoder is not exported at the transformers top level; its
    # text_encoder/config.json is a flat t5_gemma_module config (te.model_type).
    ("prx", "te"): (
        "transformers.models.t5gemma.modeling_t5gemma.T5GemmaEncoder",
        None,
        "transformers.models.t5gemma.configuration_t5gemma.T5GemmaModuleConfig",
    ),
}

#: Definition id → why the installed transformers cannot construct its encoder from the
#: definition. Empty: every priced encoder builds.
_UNBUILT_REASONS: dict[str, str] = {}

_T5_CLASSES = {"T5EncoderModel", "UMT5EncoderModel"}
_LOADED_BPP = {"torch.float32": 4, "torch.float16": 2, "torch.bfloat16": 2}
_REFUSAL_LINE = re.compile(
    r"Text encoder config 'te\d*' states no (vocab_size|hidden_size) — the quantized encoder is budgeted at its "
    r"loaded size\."
)


def _rels() -> list[str]:
    return sorted(str(p.relative_to(_FAMILIES)).replace("\\", "/") for p in _FAMILIES.glob("*/definitions/*.yaml"))


_DEFS = {rel: _definition(rel) for rel in _rels()}


def _oracle_prefixes(arch: dict) -> list[str]:
    heads = {key.partition(".")[0] for key in arch if "." in key}
    return sorted(head for head in heads if re.fullmatch(r"te\d*", head))


def _oracle_config(arch: dict, prefix: str) -> dict:
    return {key[len(prefix) + 1:]: value for key, value in arch.items() if key.startswith(prefix + ".")}


def _oracle_dim(config: dict, *names: str) -> int | None:
    levels = [config]
    for sub in ("text_config", "text_config_dict"):
        if isinstance(config.get(sub), dict):
            levels.append(config[sub])
    for level in levels:
        for name in names:
            value = level.get(name)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


def _oracle_class(config: dict) -> str | None:
    archs = config.get("architectures")
    if isinstance(archs, list) and archs:
        return archs[0]
    return config.get("_class_name")


def _oracle_embedding(config: dict) -> int | None:
    vocab = _oracle_dim(config, "vocab_size")
    width = _oracle_dim(config, "hidden_size", "d_model")
    return vocab * width if vocab and width else None


def _oracle_wo(config: dict) -> int:
    if _oracle_class(config) not in _T5_CLASSES:
        return 0
    return config["num_layers"] * config["d_model"] * config["d_ff"]


def _oracle_count(arch: dict) -> int | None:
    prefixes = _oracle_prefixes(arch)
    if not prefixes:
        return None
    total = 0
    for prefix in prefixes:
        config = _oracle_config(arch, prefix)
        embedding = _oracle_embedding(config)
        if embedding is None:
            return None
        total += embedding + _oracle_wo(config)
    return total


def _loaded_bpp(defn) -> int:
    return _LOADED_BPP.get(defn.detected_precision.get("text_encoder"), 2)


def _full_te_mb(defn) -> float:
    disk = float(defn.model_size_mb.get("text_encoder") or 0)
    if disk > 0:
        return disk
    return _get_te_params(defn.family) * 1e9 * _loaded_bpp(defn) / MIB


def _priced() -> list[str]:
    return [
        rel
        for rel, defn in _DEFS.items()
        if defn.id not in _INCOMPLETE_REASONS and _full_te_mb(defn) > 0 and _oracle_count(defn.architecture_params)
    ]


def _listed() -> list[str]:
    return [rel for rel, defn in _DEFS.items() if defn.id in _INCOMPLETE_REASONS]


def _stripped(defn):
    other = copy.copy(defn)
    other.architecture_params = {
        key: value for key, value in defn.architecture_params.items() if not re.match(r"te\d*\.", key)
    }
    return other


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("rel", _priced())
def test_the_embedding_share_is_charged_at_the_loaded_precision(rel, scheme):
    defn = _DEFS[rel]
    bpp = _loaded_bpp(defn)
    full = _full_te_mb(defn)
    none_peak = _peak(defn, "none")
    rest = none_peak - full
    u = min(_oracle_count(defn.architecture_params) * bpp / MIB, full)
    want = rest + (full - u) * ((_QUANT_BITS[scheme] / 8) / bpp) + u
    assert _peak(defn, scheme) == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("rel", _priced())
def test_none_and_bf16_leave_the_encoder_as_loaded(rel):
    defn = _DEFS[rel]
    stripped = _stripped(defn)
    assert _peak(defn, "none") == _peak(defn, "bf16") == _peak(stripped, "none") == _peak(stripped, "bf16")


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("rel", _listed())
def test_a_listed_definition_is_refused_at_every_scheme(rel, scheme):
    defn = _DEFS[rel]
    report = _report(defn, {"te_quantization": scheme})
    assert report.caching_peak_mb == _peak(defn, "none")
    lines = _te_warnings(report)
    assert len(lines) == 1
    assert _REFUSAL_LINE.fullmatch(lines[0]), lines[0]
    with pytest.raises(TextEncoderConfigIncomplete):
        _te_unquantized_params(defn.architecture_params)


def test_every_registered_definition_is_priced_listed_or_has_no_encoder():
    assert len(_DEFS) == 60
    priced = set(_priced())
    listed = set(_listed())
    no_encoder = {rel for rel, defn in _DEFS.items() if _full_te_mb(defn) <= 0}
    for rel in _DEFS:
        assert (rel in priced) + (rel in listed) + (rel in no_encoder) == 1, rel
    assert {_DEFS[rel].id for rel in no_encoder} == _NO_ENCODER
    assert {_DEFS[rel].id for rel in listed} == set(_INCOMPLETE_REASONS)
    families = {_DEFS[rel].family for rel in priced}
    assert families >= {
        "zimage", "qwen_image", "qwen_image2", "flux2", "flux3", "ltx2", "lumina2", "microsoft_lens", "minimax_h3",
        "minimax_h3_image", "moss_image", "ernie_image", "sdxl", "flux1", "chroma", "wan21", "wan22", "kandinsky5",
        "prx", "ace_step15",
    }


def _resolve(path: str):
    if "." in path:
        module, _, name = path.rpartition(".")
        return getattr(importlib.import_module(module), name)
    return getattr(importlib.import_module("transformers"), path)


def _build_on_meta(defn, prefix: str):
    import torch

    config = _oracle_config(defn.architecture_params, prefix)
    class_name, sub, config_class = _LOADED_AS.get((defn.family, prefix), (_oracle_class(config), None, None))
    values = {key: value for key, value in config.items() if "." not in key}
    if sub:
        values = dict(values[sub])
    cls = _resolve(class_name)
    conf = (_resolve(config_class) if config_class else cls.config_class).from_dict(values)
    with torch.device("meta"):
        return cls(conf)


def _encoders() -> list[tuple[str, str]]:
    return [
        (rel, prefix)
        for rel in _priced()
        if _DEFS[rel].id not in _UNBUILT_REASONS
        for prefix in _oracle_prefixes(_DEFS[rel].architecture_params)
    ]


@pytest.mark.parametrize(("rel", "prefix"), _encoders())
def test_the_config_count_is_the_meta_inventory(rel, prefix):
    defn = _DEFS[rel]
    module = _build_on_meta(defn, prefix)
    config = _oracle_config(defn.architecture_params, prefix)
    assert module.get_input_embeddings().weight.numel() == _oracle_embedding(config)
    if _oracle_class(config) in _T5_CLASSES:
        wo = sum(m.weight.numel() for name, m in module.named_modules() if name.endswith(".wo"))
        assert wo == _oracle_wo(config)


def test_an_unbuilt_encoder_is_listed_with_a_reason():
    by_id = {defn.id: rel for rel, defn in _DEFS.items()}
    for definition_id, reason in _UNBUILT_REASONS.items():
        assert reason
        rel = by_id[definition_id]
        failures = 0
        for prefix in _oracle_prefixes(_DEFS[rel].architecture_params):
            try:
                _build_on_meta(_DEFS[rel], prefix)
            except Exception:  # any construction failure keeps the entry
                failures += 1
        assert failures, f"{definition_id} builds now: take it off _UNBUILT_REASONS"


def _under_te(class_name: str, config: dict) -> dict:
    return {**{f"te.{key}": value for key, value in config.items()}, "te.architectures": [class_name]}


def _tiny_umt5():
    from transformers import UMT5Config, UMT5EncoderModel

    return UMT5EncoderModel(UMT5Config(vocab_size=64, d_model=16, d_ff=32, num_layers=2, num_heads=2, d_kv=8))


def _tiny_clip():
    from transformers import CLIPTextConfig, CLIPTextModel

    return CLIPTextModel(
        CLIPTextConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=8,
        )
    )


def _before_mb(module) -> float:
    return sum(p.numel() * p.element_size() for p in module.parameters()) / MIB


@pytest.mark.parametrize(("build", "want"), [(_tiny_umt5, 64 * 16 + 2 * 16 * 32), (_tiny_clip, 64 * 16)])
def test_the_config_path_and_the_live_path_agree(build, want):
    from app.engine.utils.vram_estimator import quantized_te_report, te_unquantized_params_of

    module = build()
    arch = _under_te(type(module).__name__, module.config.to_dict())
    count = te_unquantized_params_of(module)
    assert count == _te_unquantized_params(arch) == want
    bpp = next(module.parameters()).element_size()
    report = quantized_te_report(module, "int8")
    assert report["before_mb"] == pytest.approx(_before_mb(module), rel=1e-12)
    assert report["after_mb"] == pytest.approx(quantized_te_mb(report["before_mb"], count, bpp, "int8"), rel=1e-12)
    assert "unpriced" not in report


def test_a_class_with_declared_float32_norms_counts_the_same_on_both_paths():
    from torch import nn

    from app.engine.factories.quantization import fp32_module_names
    from app.engine.utils.vram_estimator import te_unquantized_params_of

    class _Config:
        def to_dict(self) -> dict:
            return {"vocab_size": 64, "hidden_size": 16}

    class _NormedEncoder(nn.Module):
        _keep_in_fp32_modules = ["norm"]

        def __init__(self) -> None:
            super().__init__()
            self.config = _Config()
            self.embed = nn.Embedding(64, 16)
            self.norm = nn.LayerNorm(16)
            self.proj = nn.Linear(16, 16)

        def get_input_embeddings(self) -> nn.Module:
            return self.embed

    module = _NormedEncoder()
    assert fp32_module_names(module) == {"norm"}
    arch = _under_te("_NormedEncoder", module.config.to_dict())
    assert te_unquantized_params_of(module) == 1024 == _te_unquantized_params(arch)


def test_a_module_without_an_input_embedding_is_reported_unpriced():
    from torch import nn

    from app.engine.utils.vram_estimator import quantized_te_report

    report = quantized_te_report(nn.Sequential(nn.Linear(4, 4)), "int8")
    assert report["after_mb"] == report["before_mb"]
    assert "unpriced" in report
    assert report["savings_pct"] == 0


def test_an_encoder_the_count_cannot_read_is_reported_unpriced_not_raised():
    """The report only fills a log line on the load path: a module the count cannot read never stops the job."""
    from torch import nn

    from app.engine.utils.vram_estimator import quantized_te_report

    class T5EncoderModel(nn.Module):  # a listed class, wrapped without its ``config``
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(8, 4)
            self.proj = nn.Linear(4, 4)

        def get_input_embeddings(self) -> nn.Module:
            return self.embed

    report = quantized_te_report(T5EncoderModel(), "int8")
    assert report["after_mb"] == report["before_mb"]
    assert "config" in report["unpriced"]
    assert report["savings_pct"] == 0


@pytest.mark.parametrize("scheme", ["qint8", "qint4", "qfloat8", "int8_dynamic", "fp8_dynamic"])
def test_a_scheme_the_estimator_does_not_price_is_reported_unpriced(scheme):
    report = quantized_te_report_of_tiny_clip(scheme)
    assert report["after_mb"] == report["before_mb"]
    assert scheme in report["unpriced"]
    assert report["savings_pct"] == 0


@pytest.mark.parametrize("scheme", ["none", "bf16"])
def test_an_unquantized_scheme_is_not_reported_unpriced(scheme):
    report = quantized_te_report_of_tiny_clip(scheme)
    assert report["after_mb"] == report["before_mb"]
    assert "unpriced" not in report


def quantized_te_report_of_tiny_clip(scheme: str) -> dict:
    from app.engine.utils.vram_estimator import quantized_te_report

    return quantized_te_report(_tiny_clip(), scheme)


def test_only_one_function_prices_a_quantized_text_encoder():
    import inspect

    import app.engine.utils.vram_estimator as estimator
    from app.engine.core.pipeline.pipeline_loading import PipelineLoadingMixin

    source = inspect.getsource(estimator)
    assert "te_effective_bpp" not in source
    assert "_te_kept_params" not in source
    loading = inspect.getsource(PipelineLoadingMixin._quantize_text_encoders)
    assert "quantized_te_report(" in loading
    assert "estimate_vram(" not in loading
    start = source.index("# ── 7. ")
    end = source.index("# ── 7b. ")
    assert start < end
    assert "_QUANT_BITS" not in source[start:end]


def test_declared_float32_norms_are_not_in_the_count():
    defn = _definition("microsoft_lens/definitions/lens_base.yaml")
    assert defn.architecture_params["te.architectures"] == ["GptOssForCausalLM"]
    assert _te_unquantized_params(defn.architecture_params) == 201_088 * 2_880 == 579_133_440
