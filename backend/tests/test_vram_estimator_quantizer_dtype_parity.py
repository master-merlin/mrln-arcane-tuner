"""The transformer inventory states the bytes ``QuantizationFactory.quantize`` leaves each parameter.

The estimator charges every parameter that is no quantized Linear weight at a precision: a kept
module at float32, a norm, convolution or bare parameter as loaded, and a quantized Linear's bias
as loaded, except under int4 (torchao casts the whole layer to bf16) and nf4 (bitsandbytes builds
a float32 layer). Those are readings of backend code; this test quantizes a tiny model, loaded
float32 and loaded bf16, under each scheme the card offers, and compares every such parameter's
element size with the inventory's charge. A scheme the card does not offer is skipped: it runs on a
card and skips on a CPU-only host.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from app.engine.factories.quantization import QuantizationFactory
from app.engine.utils.vram_estimator import _QUANT_BITS, _inventory_of


class _Tiny(nn.Module):
    _keep_in_fp32_modules = ["keep"]

    def __init__(self) -> None:
        super().__init__()
        self.keep = nn.Linear(128, 128)
        self.a = nn.Linear(128, 128)
        self.b = nn.Linear(128, 24)  # 16 does not divide 24: nvfp4 leaves it as loaded
        self.norm = nn.LayerNorm(128)
        self.conv = nn.Conv2d(4, 4, 1)
        self.bare = nn.Parameter(torch.zeros(8))


def _quantized_weight(cls: str, scheme: str) -> bool:
    return cls == "linear" or (cls == "linear_no_nvfp4" and scheme != "nvfp4")


@pytest.mark.parametrize("loaded", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
@pytest.mark.parametrize("scheme", ["int4", "int8", "fp8", "nvfp4", "nf4"])
def test_a_quantized_models_parameters_have_the_bytes_the_inventory_charges(scheme, loaded):
    if QuantizationFactory.validate_and_fallback(scheme)[1] != scheme:
        pytest.skip(f"{scheme} is not offered here")
    torch.manual_seed(0)
    model = _Tiny().to(loaded)
    model.keep.float()
    inventory = _inventory_of(model)
    n = torch.tensor([], dtype=loaded).element_size()
    e = _QUANT_BITS[scheme] / 8
    quantized = QuantizationFactory.quantize(model, scheme)
    params = dict(quantized.named_parameters())
    checked = 0
    for name, _, cls in inventory.params:
        if _quantized_weight(cls, scheme):
            continue
        assert params[name].element_size() == inventory.bpp(cls, scheme, n, e), (name, cls, params[name].dtype)
        checked += 1
    assert checked >= 8
    bias = params["a.bias"].dtype
    if scheme == "int4":
        assert bias == torch.bfloat16
    elif scheme == "nf4":
        assert bias == torch.float32
    else:
        assert bias == loaded
    weight = quantized.a.weight
    assert not (type(weight.data) is torch.Tensor and weight.dtype == loaded), type(weight)
