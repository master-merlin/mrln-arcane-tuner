"""The vendored Ming-Image DiT (``ming_image/vendor/``).

The transformer is the checkpoint's own ``DiffusionTransformer`` class from
``inclusionAI/Ming-Image`` @ ``041945f5``; diffusers 0.41.0 ships nothing like it (the stock
``ZImageTransformer2DModel`` has learned pad tokens and one caption stream). What this file holds
it to, on tiny CPU configs only:

* a config-built model saved with ``save_pretrained`` reloads with zero missing and zero unexpected
  keys, and under ``zero_masked`` padding it has no pad-token parameters;
* the second caption stream (``cap_feats_2``) is appended raw: it changes the output, and a second
  stream of width ``cap_feat_dim`` instead of ``dim`` is refused;
* the time embedder sees ``t * t_scale`` (the driver passes ``t`` in [0, 1]);
* the package re-exports the class lazily, and REVISION names the pinned commit.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import torch

VENDOR_PKG = "app.engine.models.families.ming_image.vendor"
VENDOR_DIR = (
    Path(__file__).resolve().parents[4]
    / "app" / "engine" / "models" / "families" / "ming_image" / "vendor"
)
UPSTREAM_COMMIT = "041945f5c36d20cbf0fc6debc0a810a747e19644"

# Head width 32 / 2 = 16 = sum(axes_dims). Everything else is the checkpoint's value.
TINY = {
    "dim": 32,
    "n_layers": 2,
    "n_refiner_layers": 1,
    "n_heads": 2,
    "n_kv_heads": 2,
    "cap_feat_dim": 24,
    "axes_dims": [4, 6, 6],
    "axes_lens": [64, 32, 32],
    "in_channels": 16,
    "alignment_padding_mode": "zero_masked",
    "multi_frame_output": False,
}


def _dit_class():
    return importlib.import_module(VENDOR_PKG).DiffusionTransformer


def _tiny_dit(seed: int = 0):
    torch.manual_seed(seed)
    model = _dit_class()(**TINY)
    # Fresh nn.Linear weights are fine; make every parameter non-trivial so outputs move.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model.eval()


def _inputs(seed: int = 1, n_query: int = 5, n_direct: int = 7):
    g = torch.Generator().manual_seed(seed)
    x = [torch.randn(16, 1, 8, 8, generator=g)]
    query = [torch.randn(n_query, TINY["cap_feat_dim"], generator=g)]
    direct = [torch.randn(n_direct, TINY["dim"], generator=g)]
    return x, query, direct


def test_dit_loads_with_zero_missing_and_unexpected_keys(tmp_path):
    model = _tiny_dit()
    assert model.x_pad_token is None
    assert model.cap_pad_token is None
    model.save_pretrained(tmp_path)
    reloaded, info = _dit_class().from_pretrained(
        tmp_path, output_loading_info=True, torch_dtype=torch.float32,
    )
    assert info["missing_keys"] == []
    assert info["unexpected_keys"] == []
    for (name, a), (_, b) in zip(model.state_dict().items(), reloaded.state_dict().items()):
        assert torch.equal(a, b), name


def test_second_stream_changes_the_output_and_is_not_embedded():
    model = _tiny_dit()
    x, query, direct_a = _inputs()
    direct_b = [direct_a[0] + 1.0]
    t = torch.tensor([0.5])
    with torch.no_grad():
        out_a = model(x, t, query, cap_feats_2=direct_a, return_dict=False)[0][0]
        out_b = model(x, t, query, cap_feats_2=direct_b, return_dict=False)[0][0]
    assert out_a.shape == (16, 1, 8, 8)
    assert not torch.allclose(out_a, out_b)

    wrong_width = [torch.randn(7, TINY["cap_feat_dim"])]
    with torch.no_grad(), pytest.raises(RuntimeError):
        model(x, t, query, cap_feats_2=wrong_width, return_dict=False)


def test_dit_embedder_sees_t_times_1000():
    model = _tiny_dit()
    seen: list[torch.Tensor] = []
    model.t_embedder.register_forward_pre_hook(lambda _m, args: seen.append(args[0].clone()))
    x, query, direct = _inputs()
    with torch.no_grad():
        model(x, torch.tensor([0.75]), query, cap_feats_2=direct, return_dict=False)
    assert len(seen) == 1
    assert seen[0].tolist() == [750.0]


def test_vendor_package_reexports_lazily_and_names_its_revision():
    pkg = importlib.import_module(VENDOR_PKG)
    assert "DiffusionTransformer" in pkg.__all__
    from app.engine.models.families.ming_image.vendor.transformer_ming_image import (
        DiffusionTransformer,
    )

    assert pkg.DiffusionTransformer is DiffusionTransformer
    with pytest.raises(AttributeError):
        pkg.NoSuchThing  # noqa: B018
    assert UPSTREAM_COMMIT in (VENDOR_DIR / "REVISION").read_text(encoding="utf-8")
    readme = (VENDOR_DIR / "README.md").read_text(encoding="utf-8")
    assert UPSTREAM_COMMIT in readme
    assert "Apache" in readme
