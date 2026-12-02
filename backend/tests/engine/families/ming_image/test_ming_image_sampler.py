"""The Ming-Image preview sampler against the pinned reference sampling path.

The reference is ``vendor/reference/pipeline.py`` (diffusion/pipeline.py) driven by
``vendor/reference/reference_sample.py`` (diffusion/generator.py's ``sample``). Tiny real parts:
the vendored DiT (head 16 = sum(axes_dims)) and a stock ``AutoencoderKLQwenImage`` with 4 input
channels. No weights, no GPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from PIL import Image

from app.engine.core.definitions import ModelDefinition

DEFINITION = (
    Path(__file__).resolve().parents[4]
    / "app" / "engine" / "models" / "families" / "ming_image" / "definitions" / "design_0_2.yaml"
)
TINY_DIT = {
    "dim": 32, "n_layers": 2, "n_refiner_layers": 1, "n_heads": 2, "n_kv_heads": 2,
    "cap_feat_dim": 24, "axes_dims": [4, 6, 6], "axes_lens": [64, 32, 32], "in_channels": 16,
    "alignment_padding_mode": "zero_masked", "multi_frame_output": False,
}
# scheduler/scheduler_config.json of inclusionAI/Ming-Image-0.2-Design @ 0d203f80, verbatim.
PINNED_SCHEDULER_CONFIG = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "_diffusers_version": "0.37.0.dev0",
    "num_train_timesteps": 1000,
    "use_dynamic_shifting": False,
    "shift": 6.0,
}
SCALING = 8.0064


def _definition() -> ModelDefinition:
    return ModelDefinition(**yaml.safe_load(DEFINITION.read_text(encoding="utf-8")))


def _tiny_dit(seed: int = 0, dtype: torch.dtype = torch.float32):
    from app.engine.models.families.ming_image.vendor import DiffusionTransformer

    torch.manual_seed(seed)
    model = DiffusionTransformer(**TINY_DIT).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model.to(dtype)


def _tiny_vae(seed: int = 0):
    from diffusers import AutoencoderKLQwenImage

    torch.manual_seed(seed)
    vae = AutoencoderKLQwenImage(
        base_dim=8, z_dim=16, dim_mult=[1, 2], num_res_blocks=1, attn_scales=[],
        temperal_downsample=[False], input_channels=4,
    ).eval()
    # What the checkpoint's vae/config.json carries beside the class's own keys.
    vae.register_to_config(scaling_factor=SCALING, shift_factor=0.0)
    return vae


def _streams(seed: int = 3, n_query: int = 20, n_direct: int = 6):
    """Short streams: the tiny DiT's caption axis holds 64 positions (axes_lens[0])."""
    g = torch.Generator().manual_seed(seed)
    query = torch.randn(n_query, TINY_DIT["cap_feat_dim"], generator=g)
    direct = torch.randn(n_direct, TINY_DIT["dim"], generator=g)
    return query, direct


def _sampler(model, vae, query, direct, **config):
    from app.engine.models.families.ming_image.driver import MingConditioning, MingImageDriver
    from app.engine.models.families.ming_image.sampler import MingImageSampler

    definition = _definition()
    driver = MingImageDriver(definition, torch.device("cpu"))
    driver.assign_components({"unet": model, "vae": vae})

    def encode_text(captions, dtype, batch=None):
        return MingConditioning(query=[query.to(dtype)], direct=[direct.to(dtype)])

    pipeline = SimpleNamespace(
        definition=definition, config={"sampling_min_free_vram_fraction": 0, **config},
        device=torch.device("cpu"), model=model, vae=vae, driver=driver, encode_text=encode_text,
        _get_primary_model=lambda: model,
    )
    return MingImageSampler(pipeline)


def _record_decode(vae) -> list[torch.Tensor]:
    seen: list[torch.Tensor] = []
    real = vae.decode

    def decode(z, *args, **kwargs):
        seen.append(z.detach().clone())
        return real(z, *args, **kwargs)

    vae.decode = decode
    return seen


# --- Schedule ---------------------------------------------------------------------------------


def _reference_timesteps(tmp_path, num_steps: int, image_seq_len: int) -> torch.Tensor:
    """The scheduler exactly as the reference builds and sets it (generator.py 217-218,
    pipeline.py 524-546)."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    from tests.engine.families.ming_image.vendor.reference.pipeline import calculate_shift

    (tmp_path / "scheduler").mkdir(exist_ok=True)
    (tmp_path / "scheduler" / "scheduler_config.json").write_text(json.dumps(PINNED_SCHEDULER_CONFIG))
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(tmp_path, subfolder="scheduler")
    scheduler.config["use_dynamic_shifting"] = True
    if image_seq_len >= 4096:
        scheduler.config["max_image_seq_len"] = image_seq_len
        scheduler.config["max_shift"] = 1.35
    else:
        scheduler.config["max_image_seq_len"] = 4096
        scheduler.config["max_shift"] = 1.15
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096),
        scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )
    scheduler.sigma_min = 0.0
    scheduler.set_timesteps(num_steps, device="cpu", mu=mu)
    return scheduler.timesteps


@pytest.mark.parametrize("image_seq_len", [1024, 4096, 16384])
def test_schedule_matches_the_reference_scheduler_as_executed(tmp_path, image_seq_len):
    """Whatever ``mu`` the reference computes for the image size, its schedule is ours."""
    sampler = _sampler(_tiny_dit(), _tiny_vae(), *_streams())
    ours = sampler.timesteps(12)
    assert torch.equal(ours, _reference_timesteps(tmp_path, 12, image_seq_len))


def test_schedule_at_1024_is_the_static_shift_of_six():
    """The reference's forced ``use_dynamic_shifting`` lands in the config dict only, never in
    ``config.use_dynamic_shifting``: the executed schedule is the checkpoint's static shift 6.0."""
    sampler = _sampler(_tiny_dit(), _tiny_vae(), *_streams())
    timesteps = sampler.timesteps(12)
    sigmas = sampler._get_scheduler().sigmas
    assert len(timesteps) == 12
    assert timesteps[0].item() == 1000.0
    s = 1.0 - 1.0 / 11.0
    assert sigmas[1].item() == pytest.approx(6.0 * s / (1.0 + 5.0 * s), abs=1e-6)  # 0.98361
    assert sigmas[-2].item() == 0.0 and sigmas[-1].item() == 0.0


# --- Denoise contracts ------------------------------------------------------------------------


class _DitDouble(torch.nn.Module):
    """Returns +1 everywhere; records the autocast state and the input dtypes of every call."""

    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, dtype=dtype))
        self.calls: list[dict] = []

    def forward(self, x, t, cap_feats, cap_feats_2=None, return_dict=True):
        self.calls.append({
            "autocast": torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"),
            "x_dtype": x[0].dtype, "t": t.detach().clone(),
        })
        return ([torch.ones_like(xi) for xi in x],)


def _record_steps(monkeypatch) -> list[dict]:
    from diffusers import FlowMatchEulerDiscreteScheduler

    seen: list[dict] = []
    real = FlowMatchEulerDiscreteScheduler.step

    def step(self, model_output, timestep, sample, *args, **kwargs):
        seen.append({"out": model_output.detach().clone(), "sample_dtype": sample.dtype})
        return real(self, model_output, timestep, sample, *args, **kwargs)

    monkeypatch.setattr(FlowMatchEulerDiscreteScheduler, "step", step)
    return seen


def test_sampler_negates_the_dit_output_once(monkeypatch):
    steps = _record_steps(monkeypatch)
    sampler = _sampler(_DitDouble(), _tiny_vae(), *_streams())
    noise = torch.zeros(1, 16, 4, 4)
    sampler.denoise(noise, sampler.encode_prompt("p"), 3, 1.0, 0)
    assert len(steps) == 3
    assert all(torch.equal(s["out"], torch.full_like(s["out"], -1.0)) for s in steps)


def test_sampler_runs_the_fp32_trajectory_without_autocast(monkeypatch):
    steps = _record_steps(monkeypatch)
    dit = _DitDouble(dtype=torch.bfloat16)
    sampler = _sampler(dit, _tiny_vae(), *_streams())
    latents = sampler.denoise(torch.zeros(1, 16, 4, 4), sampler.encode_prompt("p"), 3, 2.0, 0)
    assert latents.dtype == torch.float32
    assert dit.calls and not [c for c in dit.calls if c["autocast"]]
    assert {c["x_dtype"] for c in dit.calls} == {torch.bfloat16}  # the DiT's own dtype
    assert {s["out"].dtype for s in steps} == {torch.float32}
    assert {s["sample_dtype"] for s in steps} == {torch.float32}
    # The DiT's time is the inverted flow time (1000 - t) / 1000: 0 at the first step.
    assert dit.calls[0]["t"].tolist() == [0.0, 0.0]


def test_decode_drops_alpha():
    class _Vae(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(temperal_downsample=[False, True, True])
            self.seen = None

        def decode(self, z, return_dict=True):
            self.seen = z.detach().clone()
            rgba = torch.zeros(1, 4, 1, 8, 8)
            rgba[:, 0] = 1.0   # red at full
            rgba[:, 3] = -1.0  # alpha fully transparent: dropped
            return (rgba,)

    vae = _Vae()
    sampler = _sampler(_tiny_dit(), vae, *_streams())
    z = torch.randn(1, 16, 1, 1)
    image = sampler.decode_latents(z)
    assert isinstance(image, Image.Image)
    assert image.mode == "RGB" and image.size == (8, 8)
    assert image.getpixel((0, 0)) == (255, 128, 128)  # the reference's round(x * 255)
    assert vae.seen.shape == (1, 16, 1, 1, 1)
    assert torch.allclose(vae.seen[:, :, 0], z / SCALING)


# --- Against the reference --------------------------------------------------------------------


def _reference_decode_input(tmp_path, model, vae, query, direct, steps, cfg, seed, size):
    from tests.engine.families.ming_image.vendor.reference.reference_sample import ReferenceGenerator

    (tmp_path / "scheduler").mkdir(exist_ok=True)
    (tmp_path / "scheduler" / "scheduler_config.json").write_text(json.dumps(PINNED_SCHEDULER_CONFIG))
    generator = ReferenceGenerator(
        transformer=model, vae=vae, scheduler_path=str(tmp_path), vision_dim=TINY_DIT["cap_feat_dim"],
        use_identity_mlp=True, text_encoder_norm=False, mlp_state_dict={}, device="cpu",
    )
    seen = _record_decode(vae)
    generator.sample(
        query.unsqueeze(0), steps=steps, cfg=cfg, seed=seed, height=size, width=size,
        directvlm_hidden_states=direct.unsqueeze(0),
    )
    return seen[-1]


@pytest.mark.parametrize("guidance", [1.0, 3.0])
def test_cfg_matches_the_reference_with_zeroed_streams(tmp_path, guidance):
    """The whole preview path -- noise, schedule, time, both streams, CFG against zeros of both
    streams, the negation and the decode scaling -- equals the reference's."""
    query, direct = _streams()
    size, steps, seed = 32, 4, 7
    reference = _reference_decode_input(
        tmp_path, _tiny_dit(), _tiny_vae(), query, direct, steps, guidance, seed, size,
    )
    vae = _tiny_vae()
    sampler = _sampler(_tiny_dit(), vae, query, direct)
    seen = _record_decode(vae)
    sampler._sample_single(
        {"prompt": "p", "seed": seed, "width": size, "height": size,
         "num_inference_steps": steps, "guidance_scale": guidance},
        0,
    )
    assert seen[-1].shape == reference.shape
    torch.testing.assert_close(seen[-1], reference, atol=1e-5, rtol=1e-5)


def test_short_run_writes_a_preview(tmp_path, monkeypatch):
    from app.engine.models.families.ming_image.sampler import MingImageSampler
    from app.engine.models.families.ming_image.trainer import MingImageTrainer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    query, direct = _streams()
    trainer = object.__new__(MingImageTrainer)
    trainer.definition = _definition()
    trainer.device = torch.device("cpu")
    trainer.config = {
        "sample_every_n_steps": 1, "sampling_min_free_vram_fraction": 0,
        "output_dir": str(tmp_path / "out"), "lora_name": "t",
        "sample_prompts": [{"prompt": "a poster", "width": 32, "height": 32,
                            "num_inference_steps": 2, "seed": 1}],
    }
    trainer.components = {"unet": _tiny_dit(), "vae": _tiny_vae()}
    trainer._setup_family()
    trainer._assign_components()
    trainer.text_cache = {"a poster": (query, direct)}
    trainer._te_unloaded = True
    sampler = trainer._create_sampler()
    assert isinstance(sampler, MingImageSampler)
    paths = [p for step in (0, 1) if sampler.should_sample(step) for p in sampler.generate_samples(step)]
    assert len(paths) == 2
    assert all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in paths)
