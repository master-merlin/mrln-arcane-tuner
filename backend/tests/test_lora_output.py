"""
Tests for LoRA output and ecosystem compatibility.
Phase 5: Validates key naming, metadata, and dtype against working reference LoRA files.
"""

import pytest
import os
import torch
from types import SimpleNamespace
from unittest.mock import MagicMock
from peft import LoraConfig, get_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from app.engine.components.checkpoints import CheckpointManager
from app.engine.core.pipeline.saver_base import GenericLoRASaver
from app.engine.utils.lora_conversion import convert_peft_to_kohya
from app.engine.utils.lora_scale import export_adapter, export_scale, fold_scale
from tests.support.savers import components, saver_key, savers, trained_delta
from tests.support.stub_loop import tiny_lora


# ── Reference File Paths ─────────────────────────────────────────────────

SDXL_REF = os.path.join(os.path.dirname(__file__), "..", "outputs", "sdxl_working.safetensors")
FLUX_REF = os.path.join(os.path.dirname(__file__), "..", "outputs", "flux2-klein-base-9b_working.safetensors")

HAS_SDXL_REF = os.path.exists(SDXL_REF)
HAS_FLUX_REF = os.path.exists(FLUX_REF)


# ── Conversion Tests ─────────────────────────────────────────────────────


class TestConvertPeftToKohya:
    """Tests for the PEFT → Kohya key conversion utility."""

    def test_lora_a_becomes_lora_down(self):
        """lora_A.weight should map to lora_down.weight in Kohya format."""
        sd = {"lora_unet.some.module.lora_A.weight": torch.randn(32, 640)}
        result = convert_peft_to_kohya(sd, model_type="sdxl", alpha=8.0)
        assert "lora_unet_some_module.lora_down.weight" in result

    def test_lora_b_becomes_lora_up(self):
        """lora_B.weight should map to lora_up.weight in Kohya format."""
        sd = {"lora_unet.some.module.lora_B.weight": torch.randn(640, 32)}
        result = convert_peft_to_kohya(sd, model_type="sdxl", alpha=8.0)
        assert "lora_unet_some_module.lora_up.weight" in result

    def test_alpha_injection(self):
        """Every module should get an alpha key when alpha is provided."""
        sd = {
            "lora_unet.mod1.lora_A.weight": torch.randn(32, 640),
            "lora_unet.mod1.lora_B.weight": torch.randn(640, 32),
        }
        result = convert_peft_to_kohya(sd, model_type="sdxl", alpha=16.0)
        assert "lora_unet_mod1.alpha" in result
        assert result["lora_unet_mod1.alpha"].item() == 16.0

    def test_alpha_dtype_is_float32(self):
        """Alpha tensors should always be float32 regardless of weight dtype."""
        sd = {"lora_unet.x.lora_A.weight": torch.randn(4, 8)}
        result = convert_peft_to_kohya(sd, alpha=1.0)
        alpha_keys = [k for k in result if ".alpha" in k]
        for k in alpha_keys:
            assert result[k].dtype == torch.float32

    def test_te1_prefixing(self):
        """Text encoder 1 keys should keep lora_te1 prefix."""
        sd = {"lora_te1.base_model.model.encoder.q_proj.lora_A.weight": torch.randn(4, 768)}
        result = convert_peft_to_kohya(sd, alpha=8.0)
        converted_keys = [k for k in result if k.startswith("lora_te1")]
        assert len(converted_keys) >= 1

    def test_te2_prefixing(self):
        """Text encoder 2 keys should keep lora_te2 prefix."""
        sd = {"lora_te2.base_model.model.encoder.v_proj.lora_B.weight": torch.randn(768, 4)}
        result = convert_peft_to_kohya(sd, alpha=8.0)
        converted_keys = [k for k in result if k.startswith("lora_te2")]
        assert len(converted_keys) >= 1

    def test_dots_are_replaced_with_underscores(self):
        """Module path dots should become underscores in Kohya format."""
        sd = {"lora_unet.down_blocks.0.attentions.0.to_q.lora_A.weight": torch.randn(4, 8)}
        result = convert_peft_to_kohya(sd, alpha=1.0)
        for k in result:
            if ".lora_down.weight" in k or ".lora_up.weight" in k:
                # Key format: lora_unet_down_blocks_0_attentions_0_to_q.lora_down.weight
                # The module prefix (before .lora_down) should have no dots
                prefix = k.split(".lora_down.weight")[0] if ".lora_down.weight" in k else k.split(".lora_up.weight")[0]
                assert "." not in prefix, f"Dots found in module prefix: {prefix}"

    def test_base_model_prefix_stripped(self):
        """PEFT 'base_model.model.' prefix should be stripped."""
        sd = {"lora_unet.base_model.model.mid_block.to_q.lora_A.weight": torch.randn(4, 8)}
        result = convert_peft_to_kohya(sd, alpha=1.0)
        assert not any("base_model" in k for k in result)

    def test_empty_input(self):
        """Empty state dict should produce empty output with no alphas."""
        result = convert_peft_to_kohya({}, alpha=8.0)
        assert len(result) == 0


# ── SDXL Saver Tests ─────────────────────────────────────────────────────


class TestSDXLSaver:
    """Tests for the SDXL LoRA saver."""

    def test_save_produces_kohya_format(self, tmp_path):
        """SDXLSaver output should use Kohya-style key naming."""
        from app.engine.models.families.sdxl.saver import SDXLSaver

        saver = SDXLSaver()

        # Create a minimal PEFT-wrapped mock
        unet = MagicMock()
        mock_lora_cfg = MagicMock(r=4, lora_alpha=4)
        unet.peft_config = {"default": mock_lora_cfg}

        # Simulate get_peft_model_state_dict output
        mock_sd = {
            "base_model.model.mid_block.attentions.0.to_q.lora_A.weight": torch.randn(4, 320),
            "base_model.model.mid_block.attentions.0.to_q.lora_B.weight": torch.randn(320, 4),
        }

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("app.engine.models.families.sdxl.saver.get_peft_model_state_dict", lambda _: mock_sd)

            path = tmp_path / "test_sdxl.safetensors"
            saver.save(
                components={"unet": unet, "config": {"network_rank": 4, "network_alpha": 4}},
                path=path,
            )

        assert path.exists()
        with safe_open(str(path), framework="pt") as f:
            keys = list(f.keys())
            # Should have lora_down, lora_up, and alpha
            down_keys = [k for k in keys if "lora_down" in k]
            up_keys = [k for k in keys if "lora_up" in k]
            alpha_keys = [k for k in keys if ".alpha" in k]
            assert len(down_keys) == 1
            assert len(up_keys) == 1
            assert len(alpha_keys) == 1

    def test_save_metadata_contains_kohya_fields(self, tmp_path):
        """SDXLSaver should write Kohya-compatible metadata."""
        from app.engine.models.families.sdxl.saver import SDXLSaver

        saver = SDXLSaver()
        unet = MagicMock()
        mock_lora_cfg = MagicMock(r=4, lora_alpha=2)
        unet.peft_config = {"default": mock_lora_cfg}
        mock_sd = {
            "base_model.model.x.lora_A.weight": torch.randn(4, 8),
            "base_model.model.x.lora_B.weight": torch.randn(8, 4),
        }

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("app.engine.models.families.sdxl.saver.get_peft_model_state_dict", lambda _: mock_sd)

            path = tmp_path / "meta_test.safetensors"
            saver.save(
                components={"unet": unet, "config": {"network_rank": 4, "network_alpha": 2, "mixed_precision": "fp16"}},
                path=path,
            )

        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata()
            assert "ss_network_module" in meta
            assert "ss_network_dim" in meta
            assert "ss_network_alpha" in meta


# ── Flux2 Saver Tests ────────────────────────────────────────────────────


class TestFlux2Saver:
    """Tests for the Flux2 LoRA saver (ai-toolkit format)."""

    def test_save_uses_peft_format(self, tmp_path):
        """Flux2Saver output should use raw PEFT key naming (lora_A/lora_B, not down/up)."""
        from app.engine.models.families.flux2.saver import Flux2Saver

        saver = Flux2Saver()
        unet = MagicMock()
        mock_lora_cfg = MagicMock(r=32, lora_alpha=32)
        unet.peft_config = {"default": mock_lora_cfg}

        mock_sd = {
            "base_model.model.double_blocks.0.img_attn.qkv.lora_A.weight": torch.randn(32, 4096),
            "base_model.model.double_blocks.0.img_attn.qkv.lora_B.weight": torch.randn(4096, 32),
        }

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("app.engine.utils.lora_scale.get_peft_model_state_dict", lambda _, adapter_name: mock_sd)

            path = tmp_path / "test_flux.safetensors"
            saver.save(
                components={"unet": unet, "config": {"network_rank": 32, "save_precision": "bf16"}},
                path=path,
            )

        assert path.exists()
        with safe_open(str(path), framework="pt") as f:
            keys = list(f.keys())
            # Should use lora_A/lora_B (NOT lora_down/lora_up)
            a_keys = [k for k in keys if "lora_A" in k]
            b_keys = [k for k in keys if "lora_B" in k]
            down_keys = [k for k in keys if "lora_down" in k]
            alpha_keys = [k for k in keys if ".alpha" in k]

            assert len(a_keys) == 1, f"Expected 1 lora_A key, got {a_keys}"
            assert len(b_keys) == 1, f"Expected 1 lora_B key, got {b_keys}"
            assert len(down_keys) == 0, "Should NOT have Kohya-style lora_down keys"
            assert len(alpha_keys) == 0, "Flux format should NOT have alpha keys"

    def test_save_uses_diffusion_model_prefix(self, tmp_path):
        """Flux2Saver keys should start with 'diffusion_model.'."""
        from app.engine.models.families.flux2.saver import Flux2Saver

        saver = Flux2Saver()
        unet = MagicMock()
        mock_lora_cfg = MagicMock(r=32, lora_alpha=32)
        unet.peft_config = {"default": mock_lora_cfg}

        mock_sd = {
            "base_model.model.single_blocks.5.linear1.lora_A.weight": torch.randn(32, 4096),
            "base_model.model.single_blocks.5.linear1.lora_B.weight": torch.randn(4096, 32),
        }

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("app.engine.utils.lora_scale.get_peft_model_state_dict", lambda _, adapter_name: mock_sd)

            path = tmp_path / "prefix_test.safetensors"
            saver.save(
                components={"unet": unet, "config": {}},
                path=path,
            )

        with safe_open(str(path), framework="pt") as f:
            for key in f.keys():
                assert key.startswith("diffusion_model."), f"Key {key} missing diffusion_model prefix"

    def test_save_default_bf16(self, tmp_path):
        """Flux2Saver should default to BF16 save precision."""
        from app.engine.models.families.flux2.saver import Flux2Saver

        saver = Flux2Saver()
        unet = MagicMock()
        mock_lora_cfg = MagicMock(r=4, lora_alpha=4)
        unet.peft_config = {"default": mock_lora_cfg}

        mock_sd = {
            "base_model.model.x.lora_A.weight": torch.randn(4, 8),
            "base_model.model.x.lora_B.weight": torch.randn(8, 4),
        }

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("app.engine.utils.lora_scale.get_peft_model_state_dict", lambda _, adapter_name: mock_sd)

            path = tmp_path / "dtype_test.safetensors"
            saver.save(
                components={"unet": unet, "config": {}},
                path=path,
            )

        with safe_open(str(path), framework="pt") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                assert t.dtype == torch.bfloat16, f"Key {key} expected bf16, got {t.dtype}"

    def test_non_lora_keys_are_filtered(self, tmp_path):
        """Keys without lora_A/lora_B should be filtered out."""
        from app.engine.models.families.flux2.saver import Flux2Saver

        saver = Flux2Saver()
        unet = MagicMock()
        mock_lora_cfg = MagicMock(r=4, lora_alpha=4)
        unet.peft_config = {"default": mock_lora_cfg}

        mock_sd = {
            "base_model.model.guidance_in.weight": torch.randn(4, 8),  # Not a LoRA key
            "base_model.model.x.lora_A.weight": torch.randn(4, 8),
            "base_model.model.x.lora_B.weight": torch.randn(8, 4),
        }

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("app.engine.utils.lora_scale.get_peft_model_state_dict", lambda _, adapter_name: mock_sd)

            path = tmp_path / "filter_test.safetensors"
            saver.save(
                components={"unet": unet, "config": {}},
                path=path,
            )

        with safe_open(str(path), framework="pt") as f:
            keys = list(f.keys())
            assert len(keys) == 2  # Only lora_A and lora_B
            assert not any("guidance_in" in k and "lora" not in k for k in keys)


# ── Reference File Validation ────────────────────────────────────────────


@pytest.mark.skipif(not HAS_SDXL_REF, reason="SDXL reference file not found")
class TestSDXLReferenceValidation:
    """Validates that our converter output would match the SDXL reference format."""

    def test_sdxl_ref_uses_kohya_format(self):
        """SDXL reference should use Kohya-style keys (lora_down/up, alphas)."""
        with safe_open(SDXL_REF, framework="pt") as f:
            keys = list(f.keys())
            down = [k for k in keys if "lora_down" in k]
            up = [k for k in keys if "lora_up" in k]
            alpha = [k for k in keys if ".alpha" in k]
            assert len(down) > 0, "SDXL ref should have lora_down keys"
            assert len(up) > 0, "SDXL ref should have lora_up keys"
            assert len(alpha) > 0, "SDXL ref should have alpha keys"
            assert len(down) == len(up), "Each module needs both down and up"
            assert len(alpha) == len(down), "Each module needs an alpha"

    def test_sdxl_ref_all_unet_prefixed(self):
        """All SDXL reference keys should start with lora_unet."""
        with safe_open(SDXL_REF, framework="pt") as f:
            for key in f.keys():
                assert key.startswith("lora_unet") or key.startswith("lora_te"), \
                    f"Unexpected prefix: {key}"

    def test_sdxl_ref_dtype_is_fp16(self):
        """SDXL reference weights should be FP16."""
        with safe_open(SDXL_REF, framework="pt") as f:
            keys = list(f.keys())
            # Check a few weight keys (alphas are always float32)
            weight_keys = [k for k in keys if ".weight" in k]
            for k in weight_keys[:5]:
                assert f.get_tensor(k).dtype == torch.float16

    def test_sdxl_ref_has_metadata(self):
        """SDXL reference should have Kohya-standard metadata."""
        with safe_open(SDXL_REF, framework="pt") as f:
            meta = f.metadata()
            assert meta is not None
            assert "format" in meta


@pytest.mark.skipif(not HAS_FLUX_REF, reason="Flux2 reference file not found")
class TestFlux2ReferenceValidation:
    """Validates that our saver output matches the Flux2 Klein reference format."""

    def test_flux_ref_uses_peft_format(self):
        """Flux reference should use raw PEFT keys (lora_A/lora_B, NOT down/up)."""
        with safe_open(FLUX_REF, framework="pt") as f:
            keys = list(f.keys())
            a_keys = [k for k in keys if "lora_A" in k]
            b_keys = [k for k in keys if "lora_B" in k]
            down_keys = [k for k in keys if "lora_down" in k]
            assert len(a_keys) > 0, "Should have lora_A keys"
            assert len(b_keys) > 0, "Should have lora_B keys"
            assert len(down_keys) == 0, "Should NOT have Kohya-style keys"
            assert len(a_keys) == len(b_keys), "Each module needs A and B"

    def test_flux_ref_no_alpha_keys(self):
        """Flux reference should NOT have alpha keys."""
        with safe_open(FLUX_REF, framework="pt") as f:
            alpha_keys = [k for k in f.keys() if ".alpha" in k]
            assert len(alpha_keys) == 0, f"Unexpected alpha keys: {alpha_keys}"

    def test_flux_ref_uses_diffusion_model_prefix(self):
        """Flux reference keys should start with 'diffusion_model.'."""
        with safe_open(FLUX_REF, framework="pt") as f:
            for key in f.keys():
                assert key.startswith("diffusion_model."), f"Key {key} missing prefix"

    def test_flux_ref_dtype_is_bf16(self):
        """Flux reference weights should be BF16."""
        with safe_open(FLUX_REF, framework="pt") as f:
            for key in list(f.keys())[:10]:
                assert f.get_tensor(key).dtype == torch.bfloat16

    def test_flux_ref_has_expected_modules(self):
        """Flux reference should have double_blocks and single_blocks modules."""
        with safe_open(FLUX_REF, framework="pt") as f:
            keys = list(f.keys())
            has_double = any("double_blocks" in k for k in keys)
            has_single = any("single_blocks" in k for k in keys)
            assert has_double, "Missing double_blocks modules"
            assert has_single, "Missing single_blocks modules"

    def test_flux_ref_dots_preserved(self):
        """Flux reference should use dots (not underscores) in module paths."""
        with safe_open(FLUX_REF, framework="pt") as f:
            keys = list(f.keys())
            # All keys should have dots in the module path
            for k in keys[:10]:
                parts = k.split(".")
                # diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight
                assert len(parts) >= 5, f"Key {k} doesn't have enough dot-separated parts"


# ── The trained strength, folded into the file ───────────────────────────


@pytest.mark.parametrize("rank, alpha, use_rslora, scale", [
    (16, 8, False, 0.5), (4, 3, False, 0.75), (16, 16, False, 1.0), (16, 8, True, 2.0),
])
def test_lora_output_scale_follows_the_config(rank, alpha, use_rslora, scale):
    assert export_scale(LoraConfig(r=rank, lora_alpha=alpha, use_rslora=use_rslora)) == scale


def test_lora_output_scale_reads_a_mock_config_as_plain_lora():
    assert export_scale(MagicMock(r=32, lora_alpha=32)) == 1.0


@pytest.mark.parametrize("fields, cause", [
    ({"r": 4, "use_dora": True}, "DoRA"),
    ({"r": 4, "rank_pattern": {"x": 4}}, "rank_pattern"),
    ({"r": 4, "alpha_pattern": {"x": 1}}, "alpha_pattern"),
    ({"r": 0}, "rank"),
    ({"r": -1}, "rank"),
])
def test_lora_output_scale_refuses_what_one_scale_cannot_carry(fields, cause):
    cfg = SimpleNamespace(**{"lora_alpha": 4, **fields})
    with pytest.raises(ValueError, match=cause):
        export_scale(cfg)


def test_lora_output_fold_scales_lora_b_only():
    a = torch.full((2, 4), 0.5, dtype=torch.bfloat16)
    b = torch.full((4, 2), 0.5, dtype=torch.bfloat16)
    bias = torch.full((4,), 0.25, dtype=torch.bfloat16)
    folded = fold_scale({"m.lora_A.weight": a, "m.lora_B.weight": b, "m.lora_B.bias": bias}, 0.5)
    assert folded["m.lora_A.weight"] is a
    for key, value in (("m.lora_B.weight", 0.25), ("m.lora_B.bias", 0.125)):
        assert folded[key].dtype == torch.float32
        assert torch.all(folded[key] == value)
    assert torch.all(b == 0.5) and torch.all(bias == 0.25)


def test_lora_output_fold_at_scale_one_returns_the_same_tensors():
    state = {"m.lora_A.weight": torch.ones(2, 4), "m.lora_B.weight": torch.ones(4, 2)}
    folded = fold_scale(state, 1.0)
    assert list(folded) == list(state)
    assert all(folded[key] is state[key] for key in state)


SAVERS = savers()
_DUAL_EXPERT = {"wan22.saver.Wan22Saver", "bernini_r.saver.BerniniRDualSaver"}
# The kohya-format savers: down/up tensors and an .alpha beside them. No other file may carry one.
_WITH_ALPHA = {
    "sdxl.saver.SDXLSaver",
    "microsoft_lens.saver.MicrosoftLensSaver",
    "hidream_o1.saver.HiDreamO1Saver",
}


def test_lora_output_saver_registry_keeps_same_named_classes_apart():
    one, two = (type("Saver", (), {"__module__": module}) for module in ("a.saver", "b.saver"))
    assert saver_key(one) != saver_key(two)
    assert len(SAVERS) >= 35
    assert _DUAL_EXPERT | _WITH_ALPHA <= SAVERS.keys()


def _run_config(rank: int, alpha: float) -> dict:
    """The run's own numbers, which the checkpoint manager hands every saver: a file must not name its alpha."""
    return {"lora_name": "x", "network_rank": rank, "network_alpha": alpha}


def _save(folder, saver_name: str, parts: dict, rank: int, alpha: float) -> list:
    """The LoRA files the saver writes, in name order."""
    folder.mkdir(exist_ok=True)
    parts = {**parts, "config": _run_config(rank, alpha)}
    SAVERS[saver_name].save(parts, folder / "x.safetensors", metadata={"step": 1})
    files = sorted(folder.glob("*.safetensors"))
    assert files, f"{saver_name} wrote no LoRA file"
    return files


def _content(path) -> tuple[dict, dict]:
    """Decoded header and each tensor's dtype, shape and bytes. Never the whole file's bytes:
    safetensors writes the header's entries in varying order."""
    with safe_open(str(path), framework="pt") as handle:
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
        return handle.metadata() or {}, {
            key: (value.dtype, value.shape, value.reshape(-1).view(torch.uint8).numpy().tobytes())
            for key, value in tensors.items()
        }


def _trained(parts: dict) -> dict[str, torch.Tensor]:
    """Each live model's trained delta. Taken before a save, so a save that changes the model can't move it."""
    return {part: trained_delta(model).clone() for part, model in parts.items() if model is not None}


def _source(path) -> str:
    """The part a file was exported from; a dual-expert saver names the expert in the file."""
    for ending, part in (("_high_noise", "unet_high"), ("_low_noise", "unet_low")):
        if path.stem.endswith(ending):
            return part
    return "unet"


def _read_delta(path) -> tuple[torch.Tensor, bool, dict]:
    """What an outside reader adds to the one trained module at strength 1.

    ComfyUI, diffusers and ai-toolkit alike: ``up @ down``, times ``alpha / rank`` only where the file
    carries an ``.alpha`` tensor under the same module name. The header plays no part in it. Only a down/up
    pair may have one: ai-toolkit drops the alpha of a lora_A/lora_B file, so the readers would disagree.
    """
    with safe_open(str(path), framework="pt") as handle:
        tensors = {key: handle.get_tensor(key).float() for key in handle.keys()}
        header = handle.metadata() or {}
    (module,) = {key.removesuffix(end) for key in tensors for end in (".lora_A.weight", ".lora_down.weight")
                 if key.endswith(end)}
    peft_pair = {f"{module}.lora_A.weight", f"{module}.lora_B.weight"}
    kohya_pair = {f"{module}.lora_down.weight", f"{module}.lora_up.weight"}
    assert tensors.keys() in (peft_pair, kohya_pair, kohya_pair | {f"{module}.alpha"}), sorted(tensors)
    down_key, up_key = sorted(tensors.keys() - {f"{module}.alpha"})  # A before B, down before up
    down, up, alpha = tensors[down_key], tensors[up_key], tensors.get(f"{module}.alpha")
    delta = up @ down
    if alpha is not None:
        delta = delta * (alpha.item() / down.shape[0])
    return delta, alpha is not None, header


def _assert_file_carries(path, trained: torch.Tensor, rank: int, own_alpha: float | None = None) -> None:
    """Read from outside, the file gives ``trained``: from its weights alone, with the rank as its alpha, or,
    for a format with ``.alpha`` tensors, by the trained ``own_alpha``."""
    assert trained.norm() > 0
    read, has_alpha, header = _read_delta(path)
    torch.testing.assert_close(read, trained, rtol=0, atol=1e-6)
    assert has_alpha == (own_alpha is not None)
    assert float(header["ss_network_dim"]) == rank
    assert float(header["ss_network_alpha"]) == (rank if own_alpha is None else own_alpha)


@pytest.mark.parametrize("saver_name", sorted(_WITH_ALPHA))
def test_lora_output_alpha_under_another_module_name_is_refused(tmp_path, saver_name):
    (path,) = _save(tmp_path, saver_name, components(saver_name, 2, 1.0), 2, 1.0)
    assert _read_delta(path)[1]
    tensors = load_file(str(path))
    (alpha_key,) = [key for key in tensors if key.endswith(".alpha")]
    tensors[f"other_{alpha_key}"] = tensors.pop(alpha_key)
    renamed = tmp_path / "renamed.safetensors"
    save_file(tensors, str(renamed))
    with pytest.raises(AssertionError, match="other_"):
        _read_delta(renamed)


@pytest.mark.parametrize("rank, alpha", [(2, 1.0), (4, 3.0), (2, 2.0), (2, 3.0), (4, 2.5)])
@pytest.mark.parametrize("saver_name", sorted(SAVERS))
def test_lora_output_every_saver_file_reloads_at_the_trained_strength(tmp_path, saver_name, rank, alpha):
    parts = components(saver_name, rank, alpha)
    trained = _trained(parts)
    files = _save(tmp_path, saver_name, parts, rank, alpha)
    if saver_name in _DUAL_EXPERT:
        assert [path.stem.rsplit("_", 2)[1] for path in files] == ["high", "low"]
        high, low, active = (trained[part] for part in ("unet_high", "unet_low", "unet"))
        assert not any(torch.equal(one, two) for one, two in ((high, low), (high, active), (low, active)))
    else:
        assert len(files) == 1
    for path in files:
        _assert_file_carries(path, trained[_source(path)], rank, alpha if saver_name in _WITH_ALPHA else None)


@pytest.mark.parametrize("saver_name", sorted(SAVERS))
def test_lora_output_save_leaves_the_live_adapter_unscaled(tmp_path, saver_name):
    parts = components(saver_name, 2, 1.0)
    before = {(part, name): p.detach().clone()
              for part, model in parts.items() for name, p in model.named_parameters()}
    strength = _trained(parts)
    _save(tmp_path, saver_name, parts, 2, 1.0)
    for part, model in parts.items():
        for name, p in model.named_parameters():
            assert torch.equal(p, before[part, name]), f"{part}.{name} changed"
        assert torch.equal(trained_delta(model), strength[part]), f"{part}: the live scale changed"


@pytest.mark.parametrize("saver_name", ["qwen_image.saver.QwenImageSaver", "wan22.saver.Wan22Saver"])
def test_lora_output_two_saves_in_a_row_hold_the_same_content(tmp_path, saver_name):
    parts = components(saver_name, 2, 1.0)
    first, second = ([_content(path) for path in _save(tmp_path / run, saver_name, parts, 2, 1.0)] for run in ("a", "b"))
    assert first == second


@pytest.mark.parametrize("saver_name", ["qwen_image.saver.QwenImageSaver", "wan22.saver.Wan22Saver"])
def test_lora_output_final_checkpoint_exports_the_trained_strength(tmp_path, saver_name):
    parts = components(saver_name, 2, 1.0)
    trained = _trained(parts)
    manager = CheckpointManager(str(tmp_path), saver_impl=SAVERS[saver_name])
    manager.save_checkpoint(step=1, components=parts, config=_run_config(2, 1.0), is_final=True)
    files = sorted(tmp_path.glob("*.safetensors"))
    assert len(files) == (2 if saver_name in _DUAL_EXPERT else 1)
    for path in files:
        _assert_file_carries(path, trained[_source(path)], 2)


class _OnCard(torch.Tensor):
    """Stands in for a tensor on the card: only the move to system memory is allowed."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        assert func is torch.Tensor.cpu, f"{func} ran on the card"
        with torch._C.DisableTorchFunctionSubclass():
            return args[0].as_subclass(torch.Tensor).clone()


@pytest.mark.parametrize("alpha, scale", [(1, 0.5), (2, 1.0)])
def test_lora_output_adapter_leaves_the_card_before_the_fold(monkeypatch, alpha, scale):
    model = tiny_lora(r=2, lora_alpha=alpha)
    live = {name: (p, p.device, p.detach().clone()) for name, p in model.named_parameters()}
    raw = get_peft_model_state_dict(model)
    monkeypatch.setattr("app.engine.utils.lora_scale.get_peft_model_state_dict",
                        lambda _, adapter_name: {key: value.as_subclass(_OnCard) for key, value in raw.items()})
    tensors, config = export_adapter(model)
    assert config is model.peft_config["default"]
    assert tensors.keys() == raw.keys()
    for key, value in tensors.items():
        assert type(value) is torch.Tensor and value.device.type == "cpu"
        assert torch.equal(value, raw[key] * (scale if ".lora_B." in key else 1.0))
    for name, p in model.named_parameters():
        same, device, before = live[name]
        assert p is same and p.device == device and torch.equal(p, before)


@pytest.mark.parametrize("saver_name", [
    "qwen_image.saver.QwenImageSaver",
    "flux2.saver.Flux2Saver",
    "ltx2.saver.Ltx2Saver",
    "wan21.saver.Wan21Saver",
    "wan22.saver.Wan22Saver",
    "wan22_ti2v_5b.saver.Wan22Ti2v5bSaver",
    "flux3.saver.Flux3Saver",
    "moss_image.saver.MossImageSaver",
])
def test_lora_output_save_reads_the_users_adapter_only(tmp_path, saver_name):
    parts = components(saver_name, 4, 2.0, first_adapter="other")
    assert next(iter(parts["unet"].peft_config)) == "other"
    trained = _trained(parts)
    for path in _save(tmp_path, saver_name, parts, 4, 2.0):
        _assert_file_carries(path, trained[_source(path)], 4)


@pytest.mark.parametrize("trained, file", [
    ("unet_high", "x_high_noise"), ("unet_low", "x_low_noise"), ("unet", "x_high_noise"),
])
@pytest.mark.parametrize("saver_name", sorted(_DUAL_EXPERT))
def test_lora_output_single_expert_run_exports_at_the_trained_strength(tmp_path, saver_name, trained, file):
    model = components(saver_name, 4, 3.0)[trained]
    parts = {"unet": model, "unet_high": None, "unet_low": None, trained: model}
    delta = trained_delta(model).clone()
    (path,) = _save(tmp_path, saver_name, parts, 4, 3.0)
    assert path.stem == file
    _assert_file_carries(path, delta, 4)


@pytest.mark.parametrize("refusal", ["alpha_pattern", "low noise expert"])
@pytest.mark.parametrize("saver_name", sorted(_DUAL_EXPERT))
def test_lora_output_refused_second_expert_writes_neither_file(tmp_path, saver_name, refusal):
    parts = components(saver_name, 2, 1.0)
    if refusal == "alpha_pattern":
        parts["unet_low"].peft_config["default"].alpha_pattern = {"x": 1}
    else:
        parts["unet_low"] = tiny_lora()  # its module has no WAN name
    old = dict.fromkeys(("x_high_noise.safetensors", "x_low_noise.safetensors"), b"old")
    for name, content in old.items():
        (tmp_path / name).write_bytes(content)
    with pytest.raises(ValueError, match=refusal):
        SAVERS[saver_name].save(parts, tmp_path / "x.safetensors")
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == old


class _TinySaver(GenericLoRASaver):
    architecture_name = "tiny"


def test_lora_output_bf16_file_is_one_rounding_of_the_folded_weight(tmp_path):
    model = tiny_lora(r=4, lora_alpha=3)
    up = model.base_model.model[0].lora_B["default"].weight
    with torch.no_grad():
        up.copy_(torch.linspace(0.3, 0.9, up.numel()).reshape(up.shape))
    once = (up.detach().float() * 0.75).to(torch.bfloat16)
    twice = (up.detach().to(torch.bfloat16) * 0.75).to(torch.bfloat16)
    assert not torch.equal(once, twice)

    path = tmp_path / "x.safetensors"
    _TinySaver().save({"unet": model, "config": {"save_precision": "bf16"}}, path)
    with safe_open(str(path), framework="pt") as handle:
        saved = handle.get_tensor("diffusion_model.0.lora_B.weight")
    assert saved.dtype == torch.bfloat16
    assert torch.equal(saved, once)


def test_lora_output_save_refuses_a_dora_adapter(tmp_path):
    model = tiny_lora(r=4, lora_alpha=4, use_dora=True)
    with pytest.raises(ValueError, match="DoRA"):
        _TinySaver().save({"unet": model, "config": {}}, tmp_path / "x.safetensors")
    assert not list(tmp_path.iterdir())


def test_lora_output_save_refuses_a_model_without_the_users_adapter(tmp_path):
    model = tiny_lora(adapter_name="other", r=4, lora_alpha=4)
    with pytest.raises(ValueError, match="default"):
        _TinySaver().save({"unet": model, "config": {}}, tmp_path / "x.safetensors")
    assert not list(tmp_path.iterdir())
