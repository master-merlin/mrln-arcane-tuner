"""Two declared VAE keys of the shared ``LatentManager``: ``vae.input_channels`` and
``vae.latent_sampling``.

Ming-Image's VAE (``AutoencoderKLQwenImage`` with ``input_channels 4``) takes RGBA, and its
reference encodes with ``latent_dist.mode()`` then ``(z - shift) * scaling``. A definition that
declares ``vae.input_channels: 4`` gets an opaque alpha (+1.0, the [-1, 1] encoding of 255)
appended to RGB batches; one that declares ``vae.latent_sampling: mode`` never draws from the
posterior. Without the keys every other family encodes exactly as before.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from app.engine.components.latents import LatentManager


class _Dist:
    def __init__(self, shape, value=0.5, sample_raises=False):
        self.shape = shape
        self.value = value
        self.sample_raises = sample_raises
        self.sampled = 0

    def mode(self):
        return torch.full(self.shape, self.value)

    def sample(self, generator=None):
        if self.sample_raises:
            raise AssertionError("sample() must not be called under latent_sampling=mode")
        self.sampled += 1
        return torch.full(self.shape, self.value)


class AutoencoderKLQwenImage(torch.nn.Module):
    """Fake of the Qwen-style video VAE (matched by class name): records what it encodes."""

    def __init__(self, sample_raises=False):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(
            scaling_factor=1.0, shift_factor=0.0, latents_mean=None, latents_std=None,
        )
        self.spatial_compression_ratio = 8
        self.seen: list[torch.Tensor] = []
        self.sample_raises = sample_raises
        self.dist = None

    @property
    def dtype(self):
        return torch.float32

    def encode(self, x):
        self.seen.append(x.clone())
        b, _, f, h, w = x.shape
        self.dist = _Dist((b, 16, f, h // 8, w // 8), sample_raises=self.sample_raises)
        return SimpleNamespace(latent_dist=self.dist)


def _manager(vae, arch):
    return LatentManager(vae, device=torch.device("cpu"), arch_params=arch)


def test_declared_four_channels_get_an_opaque_alpha():
    vae = AutoencoderKLQwenImage()
    rgb = torch.rand(2, 3, 16, 16) * 2 - 1
    _manager(vae, {"vae.input_channels": 4}).encode_and_cache_batch(rgb, ["a", "b"])
    seen = vae.seen[0]
    assert seen.shape == (2, 4, 1, 16, 16)
    assert torch.equal(seen[:, 3], torch.ones(2, 1, 16, 16))
    assert torch.equal(seen[:, :3, 0], rgb)

    rgba = torch.rand(2, 4, 16, 16) * 2 - 1
    _manager(vae, {"vae.input_channels": 4}).encode_and_cache_batch(rgba, ["a", "b"])
    assert torch.equal(vae.seen[1][:, :, 0], rgba)

    with pytest.raises(ValueError, match="channels"):
        _manager(vae, {"vae.input_channels": 4}).encode_and_cache_batch(
            torch.zeros(2, 2, 16, 16), ["a", "b"],
        )


def test_declared_mode_sampling_never_draws():
    vae = AutoencoderKLQwenImage(sample_raises=True)
    latents = _manager(
        vae, {"vae.latent_sampling": "mode", "vae_scaling_factor": 8.0064},
    ).encode_and_cache_batch(torch.zeros(1, 3, 16, 16), ["a"])
    assert latents.shape == (1, 16, 2, 2)
    assert torch.allclose(latents, torch.full_like(latents, 0.5 * 8.0064))

    with pytest.raises(ValueError, match="vae.latent_sampling"):
        _manager(AutoencoderKLQwenImage(), {"vae.latent_sampling": "argmax"})


def test_absent_keys_leave_every_other_family_as_before():
    vae = AutoencoderKLQwenImage()
    _manager(vae, {}).encode_and_cache_batch(torch.zeros(1, 3, 16, 16), ["a"])
    assert vae.seen[0].shape == (1, 3, 1, 16, 16)
    assert vae.dist.sampled == 1


def test_declared_input_channels_must_be_three_or_four():
    with pytest.raises(ValueError, match="vae.input_channels"):
        _manager(AutoencoderKLQwenImage(), {"vae.input_channels": 2})
