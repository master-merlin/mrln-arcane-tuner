"""The weights row charges what a quantized transformer keeps unquantized at its loaded precision.

``QuantizationFactory`` never quantizes a module the model declares in ``_keep_in_fp32_modules``,
and diffusers loads those modules in float32 whatever ``torch_dtype`` the loader asks for. On
Kandinsky 5 Pro the declared modules (the per-block modulation above all) hold 2.38 B of its
19.31 B parameters: charging the whole transformer at int8 left about 6.8 GB of a training run
unreported. The share is counted on a meta-device instance of the definition's own transformer
class, built from the ``transformer.*`` config in ``architecture_params``; it reaches the block-swap
credit too, so a swapped block takes its kept modules off the card at their loaded precision.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from app.engine.utils.vram_estimator import _QUANT_BITS, VRAMEstimator

_FAMILIES = Path(__file__).resolve().parents[1] / "app/engine/models/families"
_DEFS = sorted(_FAMILIES.glob("*/definitions/*.yaml"))
MIB = 1024 * 1024
FP32 = 4  # bytes: diffusers loads every declared module in float32
K5_PRO = "k5-i2v-pro-sft-5s"


def _definition(path: Path) -> SimpleNamespace:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SimpleNamespace(
        id=data["id"],
        family=data["family"],
        detected_precision=data.get("detected_precision") or {},
        architecture_params=data.get("architecture_params") or {},
        model_size_mb=data.get("model_size_mb") or {},
        block_topology=data.get("block_topology") or [],
    )


def _transformer_class(defn: SimpleNamespace) -> type | None:
    """The definition's transformer class: diffusers first, then the family's vendored package."""
    name = defn.architecture_params.get("transformer._class_name")
    if not name:
        return None
    import diffusers

    cls = getattr(diffusers, name, None)
    if cls is None:
        try:
            cls = getattr(importlib.import_module(f"app.engine.models.families.{defn.family}.vendor"), name, None)
        except ImportError:
            cls = None
    return cls


def _meta_instance(defn: SimpleNamespace, cls: type) -> torch.nn.Module:
    accepted = set(inspect.signature(cls.__init__).parameters)
    arch = defn.architecture_params
    config = {k[len("transformer."):]: v for k, v in arch.items() if k.startswith("transformer.")}
    with torch.device("meta"):
        return cls.from_config({k: v for k, v in config.items() if k in accepted})


@functools.cache
def _definitions_by_id() -> dict[str, SimpleNamespace]:
    return {d.id: d for d in map(_definition, _DEFS)}


def _by_id(def_id: str) -> SimpleNamespace:
    """The registered definition ``def_id``, a copy each call (a test may reassign its fields)."""
    return SimpleNamespace(**vars(_definitions_by_id()[def_id]))


@functools.cache
def _model_for(def_id: str) -> torch.nn.Module:
    """The definition's transformer on the meta device, built once (a meta model is read-only)."""
    defn = _by_id(def_id)
    return _meta_instance(defn, _transformer_class(defn))


def _kept(model: torch.nn.Module, prefix: str = "") -> int:
    """Parameters diffusers loads in float32: a declared name is a whole segment of the parameter's path.

    This is diffusers' own loading rule (``load_model_dict_into_meta``), written out here
    independently of the rule the estimator and the quantization factory share.
    """
    declared = list(type(model)._keep_in_fp32_modules or [])
    return sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith(prefix) and any(m in name.split(".") for m in declared)
    )


def _weights(defn: SimpleNamespace, **config) -> float:
    return VRAMEstimator.estimate(defn, config, check_fit=False).model_weights_mb


def _class_totals(inventory) -> dict[str, int]:
    totals: dict[str, int] = {}
    for _, numel, cls in inventory.params:
        totals[cls] = totals.get(cls, 0) + numel
    return totals


def _linear_weights_outside_kept(model: torch.nn.Module, prefix: str = "") -> int:
    """Elements of every ``nn.Linear`` weight under ``prefix`` whose path holds no declared name as a
    whole segment."""
    declared = list(getattr(type(model), "_keep_in_fp32_modules", None) or [])
    return sum(
        module.weight.numel()
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and f"{name}.weight".startswith(prefix)
        and not any(m in f"{name}.weight".split(".") for m in declared)
    )


# ── The inventory: every parameter of the transformer, with its class ──────


def test_the_inventory_classes_sum_to_every_parameter_of_kandinsky5_pro():
    from app.engine.utils.vram_estimator import _primary_inventory

    defn = _by_id(K5_PRO)
    model = _model_for(defn.id)
    inventory = _primary_inventory(defn)
    assert inventory is not None
    totals = _class_totals(inventory)
    assert sum(totals.values()) == sum(p.numel() for p in model.parameters())
    assert totals["kept"] == 2_381_539_328
    assert totals.get("linear", 0) + totals.get("linear_no_nvfp4", 0) == _linear_weights_outside_kept(model)


def test_a_class_without_kept_modules_still_has_an_inventory():
    from app.engine.utils.vram_estimator import _primary_inventory

    defn = _by_id("sdxl_base_1.0")
    assert defn.architecture_params["transformer._class_name"] == "UNet2DConditionModel"
    inventory = _primary_inventory(defn)
    assert inventory is not None
    totals = _class_totals(inventory)
    assert totals.get("kept", 0) == 0
    assert totals["linear"] > 0
    assert totals["other"] > 0


def test_a_definition_without_a_class_has_no_inventory(monkeypatch):
    from structlog.testing import capture_logs

    from app.engine.utils import vram_estimator
    from app.engine.utils.vram_estimator import _primary_inventory

    schnell = _by_id("flux1-schnell")
    assert _primary_inventory(schnell) is None
    unknown = _by_id(K5_PRO)
    unknown.architecture_params = {**unknown.architecture_params, "transformer._class_name": "NoSuchTransformer3D"}
    assert _primary_inventory(unknown) is None

    class _Unbuildable:
        def __init__(self, width: int = 1) -> None:
            pass

        @classmethod
        def from_config(cls, config):
            raise RuntimeError("cannot build")

    monkeypatch.setattr(vram_estimator, "_transformer_class", lambda family, name: _Unbuildable)
    with capture_logs() as logs:
        assert _primary_inventory(_by_id(K5_PRO)) is None
    failed = [e for e in logs if e["event"] == "vram_estimate_inventory_failed"]
    assert len(failed) == 1 and failed[0]["log_level"] == "warning"


def _five_class_inventory():
    from app.engine.utils.vram_estimator import _PrimaryInventory

    return _PrimaryInventory(
        params=(
            ("a.w", 100, "kept"),
            ("b.weight", 1000, "linear"),
            ("b.bias", 20, "linear_bias"),
            ("c.weight", 10, "linear_no_nvfp4"),
            ("d.bias", 5, "other"),
        )
    )


@pytest.mark.parametrize(
    ("scheme", "native", "effective", "whole", "under_b"),
    [
        ("none", 2, 2, 200.0, 0.0),
        ("int8", 2, 1, 325.0, 20.0),
        ("nvfp4", 2, 0.5, 402.5, 30.0),
        ("nf4", 2, 0.5, 427.5, 70.0),
        ("int4", 4, 0.5, 397.5, 30.0),  # the bias at 2 bytes, below its native 4
    ],
)
def test_bytes_above_charges_each_class_at_its_loaded_precision(scheme, native, effective, whole, under_b):
    inventory = _five_class_inventory()
    assert inventory.bytes_above(scheme, native, effective) == whole
    assert inventory.bytes_above(scheme, native, effective, prefix="b.") == under_b


@pytest.mark.parametrize(
    ("scheme", "native", "effective", "off_bytes"),
    [("none", 2, 2, 200), ("int8", 2, 1, 250), ("nvfp4", 2, 0.5, 270)],
)
def test_off_mb_is_the_native_size_of_what_bytes_above_charges(scheme, native, effective, off_bytes):
    assert _five_class_inventory().off_mb(scheme, native, effective) * MIB == pytest.approx(off_bytes, abs=1e-9)


# ── Kandinsky 5 Pro, the reported case ─────────────────────────────────────


@pytest.fixture
def no_card(monkeypatch):
    """No card: no installed backend or device decides the scheme, so each named scheme stands."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _assert_runs(*schemes: str) -> None:
    from app.engine.utils.vram_estimator import _run_scheme

    for scheme in schemes:
        want = "none" if scheme == "bf16" else scheme
        assert _run_scheme({"quantization": scheme}) == want, scheme


def test_kandinsky5_pro_unquantized_is_charged_its_float32_kept_modules(no_card):
    _assert_runs("none")
    defn = _by_id(K5_PRO)
    assert _weights(defn, quantization="none") == pytest.approx(36833 + 2_381_539_328 * 2 / MIB, abs=1e-6)


def test_bf16_is_charged_as_loaded(no_card):
    _assert_runs("none", "bf16")
    sdxl = _by_id("sdxl_base_1.0")
    assert _weights(sdxl, quantization="none") == 5135.0
    assert _weights(sdxl, quantization="bf16") == 5135.0
    k5 = _by_id(K5_PRO)
    assert _weights(k5, quantization="bf16") == _weights(k5, quantization="none")


def _k5_classes() -> tuple[int, int, int]:
    """Kandinsky 5 Pro's total, kept and quantized-Linear-weight element counts, counted in the test."""
    defn = _by_id(K5_PRO)
    model = _model_for(defn.id)
    return sum(p.numel() for p in model.parameters()), _kept(model), _linear_weights_outside_kept(model)


def test_kandinsky5_pro_at_int8_covers_its_parameter_inventory(no_card):
    _assert_runs("int8")
    defn = _by_id(K5_PRO)
    total, kept, linear = _k5_classes()
    assert kept == 2_381_539_328
    int8 = _QUANT_BITS["int8"] / 8
    inventory_mb = (linear * int8 + kept * FP32 + (total - kept - linear) * 2) / MIB
    # The stated on-disk size (36,833 MB) is the inventory rounded to whole MB, so the
    # estimate may sit that rounding (half a MB at int8) below the inventory, never more.
    assert _weights(defn, quantization="int8") >= inventory_mb - 1.0


def test_kandinsky5_pro_charges_the_kept_share_once_at_float32(no_card):
    _assert_runs("int8")
    defn = _by_id(K5_PRO)
    total, kept, linear = _k5_classes()
    disk_mb = defn.model_size_mb["transformer"]
    # Everything that is no quantized Linear weight stays as loaded: kept at 4 bytes, the rest at 2.
    want = disk_mb * 0.5 + (kept * (FP32 - 1) + (total - kept - linear) * (2 - 1)) / MIB
    assert _weights(defn, quantization="int8") == pytest.approx(want, abs=1e-6)


def test_an_unsupported_width_is_charged_as_the_scheme_it_runs_as(no_card):
    from app.engine.utils.vram_estimator import _run_scheme

    defn = _by_id(K5_PRO)
    for scheme in ("int5", "int6", "int7"):
        assert _run_scheme({"quantization": scheme}) == "int4"
    int4 = _weights(defn, quantization="int4")
    assert _weights(defn, quantization="int5") == _weights(defn, quantization="int6") == _weights(
        defn, quantization="int7"
    ) == int4


@pytest.mark.parametrize(
    ("forced", "requested", "same_as"), [(("bitsandbytes", "nf4"), "int6", "nf4"), (("auto", "none"), "nvfp4", "none")]
)
def test_a_fallback_the_card_forces_is_the_scheme_charged(monkeypatch, forced, requested, same_as):
    from app.engine.factories.quantization import QuantizationFactory
    from app.engine.utils.vram_estimator import _run_scheme

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(QuantizationFactory, "validate_and_fallback", classmethod(lambda cls, s, b="auto": forced))
    assert _run_scheme({"quantization": requested}) == forced[1]
    defn = _by_id(K5_PRO)
    assert _weights(defn, quantization=requested) == _weights(defn, quantization=same_as)


def test_an_unknown_backend_leaves_the_requested_scheme(monkeypatch):
    from app.engine.utils.vram_estimator import _run_scheme

    defn = _by_id(K5_PRO)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _assert_runs("int8")
    plain = _weights(defn, quantization="int8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _run_scheme({"quantization": "int8", "quantization_backend": "nope"}) == "int8"
    assert _weights(defn, quantization="int8", quantization_backend="nope") == plain


def test_sdxl_at_int4_charges_linear_biases_as_bf16(no_card):
    _assert_runs("int4", "nf4")
    sdxl = _by_id("sdxl_base_1.0")
    model = _model_for(sdxl.id)
    n, e = 4, 0.5  # float32 on disk; int4 and nf4 both hold half a byte per quantized weight
    linear_weights = _linear_weights_outside_kept(model)
    bias_count = sum(
        m.bias.numel() for m in model.modules() if isinstance(m, torch.nn.Linear) and m.bias is not None
    )
    assert bias_count > 0 and _kept(model) == 0
    total = sum(p.numel() for p in model.parameters())
    rest = total - linear_weights - bias_count
    full = sdxl.model_size_mb["unet"]
    biases_at_4 = full * e / n + (bias_count * (4 - e) + rest * (n - e)) / MIB
    int4 = _weights(sdxl, quantization="int4")
    assert int4 == pytest.approx(biases_at_4 - bias_count * 2 / MIB, abs=1e-6)
    assert _weights(sdxl, quantization="nf4") - int4 == pytest.approx(bias_count * 2 / MIB, abs=1e-6)


def _kept_only_inventory(numel: int):
    from app.engine.utils.vram_estimator import _PrimaryInventory

    return _PrimaryInventory(params=(("blocks.0.w", numel, "kept"),), lengths=(("blocks", 1),))


def test_the_share_cap_keeps_the_row_within_the_stated_size():
    from app.engine.utils.vram_estimator import _primary_weights_mb, _share_cap

    inventory = _kept_only_inventory(1_048_576)
    assert _primary_weights_mb(1.0, 2, 2, "none", inventory) == 2.0  # uncapped: 1.0 + 2.0
    assert _share_cap(10.0, 0.0) == 1.0


def test_the_weights_helper_refuses_without_an_inventory():
    from app.engine.utils.vram_estimator import InventoryUnavailable, _primary_weights_mb

    with pytest.raises(InventoryUnavailable):
        _primary_weights_mb(100.0, 2, 1, "int8", None)


@pytest.mark.parametrize("scheme", ["none", "int8"])
def test_an_estimate_without_an_inventory_says_so(no_card, scheme, monkeypatch):
    from structlog.testing import capture_logs

    from app.engine.utils import vram_estimator
    from app.engine.utils.vram_estimator import _NO_INVENTORY_WARNING, _uninventoried_weights_mb

    monkeypatch.setattr(vram_estimator, "_NO_INVENTORY_LOGGED", set())
    _assert_runs(scheme)
    schnell = _by_id("flux1-schnell")
    with capture_logs() as logs:
        report = VRAMEstimator.estimate(schnell, {"quantization": scheme}, check_fit=False)
    assert report.warnings.count(_NO_INVENTORY_WARNING) == 1
    e = 2 if scheme == "none" else _QUANT_BITS[scheme] / 8
    assert report.model_weights_mb == _uninventoried_weights_mb(schnell.model_size_mb["transformer"], 2, e)
    records = [r for r in logs if r["event"] == "vram_estimate_no_transformer_inventory"]
    assert len(records) == 1 and records[0]["log_level"] == "warning"
    k5 = VRAMEstimator.estimate(_by_id(K5_PRO), {"quantization": scheme}, check_fit=False)
    assert _NO_INVENTORY_WARNING not in k5.warnings


@pytest.mark.parametrize("class_name", [["FluxTransformer2DModel"], {"name": "FluxTransformer2DModel"}], ids=["list", "dict"])
def test_a_malformed_class_name_still_gets_the_warning_and_one_log_line(no_card, monkeypatch, class_name):
    from structlog.testing import capture_logs

    from app.engine.utils import vram_estimator
    from app.engine.utils.vram_estimator import _NO_INVENTORY_WARNING

    monkeypatch.setattr(vram_estimator, "_NO_INVENTORY_LOGGED", set())
    defn = _by_id("flux1-schnell")
    defn.architecture_params = {**defn.architecture_params, "transformer._class_name": class_name}
    with capture_logs() as logs:
        reports = [VRAMEstimator.estimate(defn, {"quantization": "none"}, check_fit=False) for _ in range(2)]
    assert all(_NO_INVENTORY_WARNING in r.warnings for r in reports)
    assert len([r for r in logs if r["event"] == "vram_estimate_no_transformer_inventory"]) == 1


def test_a_definition_without_an_inventory_is_logged_once_per_process(no_card, monkeypatch):
    """Every estimate says it in its report; the log says it once per definition, not per request."""
    from structlog.testing import capture_logs

    from app.engine.utils import vram_estimator
    from app.engine.utils.vram_estimator import _NO_INVENTORY_WARNING

    monkeypatch.setattr(vram_estimator, "_NO_INVENTORY_LOGGED", set())
    schnell = _by_id("flux1-schnell")
    with capture_logs() as logs:
        first = VRAMEstimator.estimate(schnell, {"quantization": "none"}, check_fit=False)
        second = VRAMEstimator.estimate(schnell, {"quantization": "int8"}, check_fit=False)
    assert _NO_INVENTORY_WARNING in first.warnings and _NO_INVENTORY_WARNING in second.warnings
    records = [r for r in logs if r["event"] == "vram_estimate_no_transformer_inventory"]
    assert len(records) == 1


def test_the_per_dtype_charge_has_one_caller():
    from app.engine.utils import vram_estimator

    source = Path(vram_estimator.__file__).read_text(encoding="utf-8")
    assert source.count("_uninventoried_weights_mb(") == 2  # its definition and the one caller


@pytest.mark.parametrize("scheme", ["none", "bf16", "int8"])
def test_a_swapped_kandinsky5_block_leaves_with_its_kept_modules_at_float32(no_card, scheme):
    _assert_runs(scheme)
    defn = _by_id(K5_PRO)
    model = _model_for(defn.id)
    group = defn.block_topology[0]
    assert group["name"] == "visual_transformer_blocks"
    prefix = f"{group['attr_path']}."
    per_block_kept = _kept(model, prefix) / group["count"]
    assert per_block_kept == 37_785_600
    swapped = round(group["count"] * 50 / 100)
    if scheme == "int8":
        block = model.get_submodule(group["attr_path"])
        in_block = sum(p.numel() for p in block.parameters()) / group["count"]
        linear_in_block = _linear_weights_outside_kept(model, prefix)
        other_in_block = in_block - per_block_kept - linear_in_block / group["count"]
        on_card_block_mb = group["approx_vram_mb"] * 0.5 + (per_block_kept * (FP32 - 1) + other_in_block) / MIB
    else:
        on_card_block_mb = group["approx_vram_mb"] + per_block_kept * (FP32 - 2) / MIB
    unswapped = _weights(defn, quantization=scheme)
    swapped_weights = _weights(defn, quantization=scheme, block_swap_config={group["name"]: 50})
    assert unswapped - swapped_weights == pytest.approx(swapped * on_card_block_mb, abs=1e-6)


def test_every_weight_path_agrees_on_one_group(no_card):
    from app.engine.utils import vram_estimator as ve

    _assert_runs(*_RUN_SCHEMES)
    defn = _by_id(K5_PRO)
    inventory = ve._primary_inventory(defn)
    group = defn.block_topology[0]
    for scheme in _RUN_SCHEMES:
        e = 2 if scheme == "none" else _QUANT_BITS[scheme] / 8
        unswapped = _weights(defn, quantization=scheme)
        gone = unswapped - _weights(defn, quantization=scheme, block_swap_config={group["name"]: 100})
        want = group["count"] * group["approx_vram_mb"] * e / 2 + inventory.bytes_above(
            scheme, 2, e, prefix=f"{group['attr_path']}."
        ) / MIB
        assert gone == pytest.approx(want, abs=1e-6), scheme


def test_a_capped_share_leaves_with_its_blocks_and_no_more():
    from app.engine.utils.vram_estimator import _block_swap_credit_mb, _primary_weights_mb, _share_cap

    inventory = _kept_only_inventory(1_048_576)
    row = _primary_weights_mb(1.0, 2, 2, "none", inventory)
    cap = _share_cap(1.0, inventory.off_mb("none", 2, 2))
    definition = SimpleNamespace(
        block_topology=[{"name": "blocks", "attr_path": "blocks", "count": 1, "approx_vram_mb": 1.0}]
    )
    credit = _block_swap_credit_mb(definition, {"block_swap_config": {"blocks": 100}}, "none", 2, 2, inventory, cap)
    assert credit == 2.0
    assert credit <= row


# ── The class: every registered definition whose transformer declares kept modules ──

#: Definitions whose transformer class the test cannot build from the definition alone, with why.
#: Each is checked below to declare no kept module anywhere in its family's code.
_UNRESOLVED_REASONS = {
    "boogu-image-base": "vendored class, not exported from the family's vendor package",
    "boogu-image-edit": "vendored class, not exported from the family's vendor package",
    "boogu-image-turbo": "vendored class, not exported from the family's vendor package",
    "flux1-schnell": "no transformer._class_name (loader: FluxTransformer2DModel)",
    "flux2-klein-base-4b": "no transformer._class_name (loader: Flux2Transformer2DModel)",
    "hidream_o1_image": "no transformer._class_name (a unified vendored model)",
    "microsoft-lens-base": "vendored class, not exported from the family's vendor package",
    "omnigen2": "vendored class, not exported from the family's vendor package",
}


def _declaring() -> list[Path]:
    out = []
    for path in _DEFS:
        defn = _definition(path)
        cls = _transformer_class(defn)
        if cls is not None and getattr(cls, "_keep_in_fp32_modules", None):
            out.append(path)
    return out


def test_the_class_covers_every_family_that_declares_kept_modules():
    families = {_definition(p).family for p in _declaring()}
    assert {"wan21", "wan22", "wan22_ti2v_5b", "bernini_r", "kandinsky5", "krea2", "minimax_h3", "flux3", "minimax_h3_image"} <= families


#: The run schemes every inventoried definition is checked at (no card patched in, so each stands).
_RUN_SCHEMES = ("none", "int4", "nf4", "nvfp4", "int8", "fp8")
#: Bytes per element of the bias of a quantized Linear, where a scheme leaves it at another
#: precision than it was loaded in: int4 casts the whole layer to bf16, nf4 builds a float32 layer.
_BIAS_BYTES = {"int4": 2, "nf4": 4}

#: Definitions whose stated primary size (``model_size_mb``, else the family table's parameter
#: count at the stated precision) differs from the size of the parameters its class builds by
#: more than 1 MB: ``definition id: (R, why)``, ``R = full_mb - total * n / MiB``. The row keeps
#: the stated size as its base; each R is measured, and each reason is what the stated number is.
_DECIMAL = "stated in decimal MB (10^6 bytes), not MiB"
_TABLE = "no model_size_mb: the family table's parameter count, rounded to 0.1 B"
_F32_STORED = "the checkpoint stores its float32 modules at 4 bytes (index total_size)"
_SDXL = "stated float32, sized as the half-precision file"
_DISK_RESIDUAL_MB: dict[str, tuple[float, str]] = {
    "minimax-h3-image-t2i": (37.108560, "the checkpoint stores three kept modules in float32"),
    "minimax-h3-fl2va": (32.844785, _F32_STORED),
    "minimax-h3-ref2va": (32.844785, _F32_STORED),
    "minimax-h3-t2va": (32.844785, _F32_STORED),
    "sdxl_base_1.0": (-4659.096695, _SDXL),
    "illustrious-xl-v2.0": (-4659.096695, _SDXL),
    "noobai-xl-v1.1": (-4659.096695, _SDXL),
    "lumina-image-2.0": (5461.380376, "stated as the float32 checkpoint in decimal MB; loaded bf16"),
    "chroma1-base": (824.718784, _DECIMAL),
    "chroma1-hd": (824.718784, _DECIMAL),
    "ernie-image-base-8b": (677.333740, _DECIMAL + ", rounded to 0.1 GB"),
    "flux1-dev": (1099.865112, _DECIMAL + ", rounded to 0.1 GB"),
    "flux1-kontext-dev": (1099.865112, _DECIMAL + ", rounded to 0.1 GB"),
    "flux2-dev": (2938.968750, _DECIMAL + ", rounded to 0.1 GB"),
    "flux2-klein-base-9b": (883.980469, _DECIMAL + ", rounded to 0.1 GB"),
    "flux3-image-klein-base": (516.229004, _DECIMAL),
    "moss-image-base": (471.265625, _DECIMAL),
    "moss-image-sft": (471.265625, _DECIMAL),
    "nucleus-image": (1567.980781, _DECIMAL),
    "qwen-image-2512": (1932.102417, _DECIMAL + ", rounded to 0.1 GB"),
    "qwen-image-edit-2509": (1932.102417, _DECIMAL + ", rounded to 0.1 GB"),
    "qwen-image-edit-2511": (1932.102417, _DECIMAL + ", rounded to 0.1 GB"),
    "zimage-base": (560.443237, _DECIMAL + ", rounded to 0.1 GB"),
    "zimage-de-turbo": (560.443237, _DECIMAL + ", rounded to 0.1 GB"),
    "bernini-r-14b": (21.865112, "stated as the family table's 14.3 B at 2 bytes"),
    "bernini-r-1.3b": (-36.233521, _TABLE),
    "hv15-480p-i2v": (-50.751038, _TABLE),
    "hv15-480p-t2v": (-50.751038, _TABLE),
    "ideogram4-fp8": (39.504150, _TABLE),
    "k5-t2v-lite-sft-5s": (-14.692017, _TABLE),
    "krea2-raw": (-38.286278, _TABLE),
    "krea2-turbo": (-38.286278, _TABLE),
    "longcat-image-base": (42.337280, _TABLE),
    "ltx2-3-base": (45.443359, _TABLE),
    "ltx2-5-base": (-167.578125, "no model_size_mb: the family table's 18.9 B is LTX-2.3's, below this class"),
    "ovis-image-base": (56.362671, _TABLE),
    "prx-sft": (55.901245, _TABLE),
    "prx-pixel-t2i": (-6.744141, _TABLE),
    "wan2.1-t2v-14b": (21.950562, _TABLE),
    "wan2.2-t2v-a14b": (21.950562, _TABLE),
    "wan2.2-i2v-a14b": (21.169312, _TABLE),
    # The family table's 14.3 B is the T2V 14B's; these two classes build 16.4 B and 1.4 B.
    "wan2.1-i2v-14b-720p": (-3995.664185, "no model_size_mb: the family table's 14.3 B is the T2V 14B's"),
    "wan2.1-i2v-14b-480p": (-3995.664185, "no model_size_mb: the family table's 14.3 B is the T2V 14B's"),
    "wan2.1-t2v-1.3b": (23713.285522, "no model_size_mb: the family table's 14.3 B is the T2V 14B's"),
}


def _inventoried() -> list[Path]:
    return [p for p in _DEFS if _definition(p).id not in _UNRESOLVED_REASONS]


def test_every_listed_residual_is_an_inventoried_definition():
    ids = {_definition(p).id for p in _inventoried()}
    assert set(_DISK_RESIDUAL_MB) <= ids, sorted(set(_DISK_RESIDUAL_MB) - ids)


@functools.cache
def _in_test_classes(model: torch.nn.Module) -> dict[str, int]:
    """Element counts of ``model`` by the test's own classes: kept, Linear weights 16 divides,
    other Linear weights, Linear biases, and the rest."""
    declared = list(getattr(type(model), "_keep_in_fp32_modules", None) or [])
    linears = {name for name, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    counts = {"kept": 0, "weight": 0, "weight_partial": 0, "bias": 0, "rest": 0}
    for name, p in model.named_parameters():
        owner, _, leaf = name.rpartition(".")
        if any(m in name.split(".") for m in declared):
            kind = "kept"
        elif owner in linears and leaf == "weight":
            kind = "weight" if all(d % 16 == 0 for d in p.shape) else "weight_partial"
        elif owner in linears and leaf == "bias":
            kind = "bias"
        else:
            kind = "rest"
        counts[kind] += p.numel()
    return counts


def _in_test_bytes(model: torch.nn.Module, scheme: str, n: float, e: float) -> float:
    """``sum(numel * bytes)`` of ``model`` once ``scheme`` runs, classed in the test."""
    c = _in_test_classes(model)
    return (
        c["kept"] * FP32
        + c["weight"] * e
        + c["weight_partial"] * (n if scheme == "nvfp4" else e)
        + c["bias"] * _BIAS_BYTES.get(scheme, n)
        + c["rest"] * n
    )


@pytest.mark.parametrize("path", _inventoried(), ids=lambda p: p.stem)
def test_every_run_scheme_charges_the_inventory_for_every_definition(no_card, path):
    from app.engine.utils import vram_estimator as ve

    _assert_runs(*_RUN_SCHEMES, "bf16")
    defn = _definition(path)
    inventory = ve._primary_inventory(defn)
    assert inventory is not None, defn.id
    model = _model_for(defn.id)
    total = sum(p.numel() for p in model.parameters())
    n = ve._bytes_per_param(ve._precision_for(defn.detected_precision, "unet"))
    disk_mb = ve._get_component_disk_mb(defn.model_size_mb, "unet")
    full_mb = disk_mb if disk_mb > 0 else ve._get_primary_params(defn.family, defn.architecture_params) * 1e9 * n / MIB
    residual = full_mb - total * n / MIB
    if defn.id in _DISK_RESIDUAL_MB:
        assert residual == pytest.approx(_DISK_RESIDUAL_MB[defn.id][0], abs=1e-3), defn.id
    else:
        assert abs(residual) <= 1.0, f"{defn.id}: stated size sits {residual:.6f} MB from its built parameters"
    resident = round(_weights(defn, quantization="none") / _weights(defn, quantization="none", expert_swap_mode="swap"))
    assert resident in (1, 2)
    assert _weights(defn, quantization="bf16") == _weights(defn, quantization="none")
    for scheme in _RUN_SCHEMES:
        e = n if scheme == "none" else _QUANT_BITS[scheme] / 8
        assert ve._share_cap(full_mb, inventory.off_mb(scheme, n, e)) == 1.0, f"{defn.id}: the cap bites at {scheme}"
        want = resident * (_in_test_bytes(model, scheme, n, e) / MIB + residual * e / n)
        assert _weights(defn, quantization=scheme) == pytest.approx(want, abs=1e-6), (defn.id, scheme)


@pytest.mark.parametrize("def_id", sorted(_UNRESOLVED_REASONS))
def test_an_unresolved_definition_declares_no_kept_module(def_id):
    paths = [p for p in _DEFS if _definition(p).id == def_id]
    assert paths, f"{def_id} is listed but not registered"
    defn = _definition(paths[0])
    assert _transformer_class(defn) is None, f"{def_id} resolves now; drop it from the list"
    family_dir = _FAMILIES / defn.family
    for source in family_dir.rglob("*.py"):
        if "tests" in source.parts:
            continue
        assert not re.search(r"_keep_in_fp32_modules\s*=", source.read_text(encoding="utf-8", errors="ignore")), (
            f"{source} declares kept modules: {def_id} needs a resolvable class"
        )
    loader = family_dir / "loader.py"
    if loader.exists():
        import diffusers

        for name in re.findall(r"diffusers(?:\.models)?\.(\w+)", loader.read_text(encoding="utf-8")):
            assert not getattr(getattr(diffusers, name, None), "_keep_in_fp32_modules", None), (
                f"{def_id}'s loader names {name}, which declares kept modules"
            )


def test_every_registered_definition_is_either_covered_or_listed():
    from app.engine.utils.vram_estimator import _primary_inventory

    covered = {_definition(p).id for p in _declaring()}
    for path in _DEFS:
        defn = _definition(path)
        if defn.id not in _UNRESOLVED_REASONS:
            assert _primary_inventory(defn) is not None, f"{defn.id}: no inventory and not listed"
        if defn.id in covered or defn.id in _UNRESOLVED_REASONS:
            continue
        cls = _transformer_class(defn)
        assert cls is not None, f"{defn.id}: class unresolved and not listed"
        assert not getattr(cls, "_keep_in_fp32_modules", None)


def _swappable() -> list[Path]:
    return [p for p in _inventoried() if _definition(p).block_topology]


@pytest.mark.parametrize("path", _swappable(), ids=lambda p: p.stem)
def test_a_full_swap_never_goes_below_zero(no_card, path):
    _assert_runs("none", "int8")
    defn = _definition(path)
    every = {g["name"]: 100 for g in defn.block_topology if isinstance(g, dict) and g.get("name")}
    for scheme in ("none", "int8"):
        assert _weights(defn, quantization=scheme, block_swap_config=every) >= 0
