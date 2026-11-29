"""A quantized text encoder's input embedding is charged at the encoder's loaded precision.

The input embedding (``vocab_size × hidden_size``) is no Linear, so no quantization backend
converts it: it stays at the bytes per parameter the encoder was loaded at, whatever its class.
On a large-vocabulary encoder (Qwen3, Qwen3.5, Gemma) that is hundreds of MB the caching peak
undercounted when it charged the whole encoder at the quantized size. An encoder whose config
states no vocabulary or width cannot be priced quantized: it is budgeted at its loaded size, and
the report says so.
"""

from __future__ import annotations

import pytest

from app.engine.utils.vram_estimator import VRAMEstimator, quantized_te_mb
from tests.test_vram_estimator_te_kept_modules import _definition

MIB = 1024 * 1024
SCHEMES = ("nvfp4", "fp8", "nf4", "int4", "int5", "int6", "int7", "int8")
_REFUSAL = "Text encoder config '{prefix}' states no {missing} — the quantized encoder is budgeted at its loaded size."


def _report(defn, config: dict):
    return VRAMEstimator.estimate(defn, config, check_fit=False)


def _peak(defn, scheme: str) -> float:
    return _report(defn, {"te_quantization": scheme}).caching_peak_mb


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
