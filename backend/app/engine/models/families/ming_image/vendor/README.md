# Ming-Image vendored code

The Ming-Image diffusion transformer, copied from the reference inference code of
[inclusionAI/Ming-Image](https://github.com/inclusionAI/Ming-Image) at commit
`041945f5c36d20cbf0fc6debc0a810a747e19644` (pinned in `REVISION`). The repository is MIT
(Copyright (c) 2026 inclusionAI); `diffusion/transformer.py` carries its own Ant Group Apache-2.0
header, which the vendored copy keeps. `transformer/config.json` of
[`inclusionAI/Ming-Image-0.2-Design`](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design)
names this class (`DiffusionTransformer`), so the checkpoint's keys load with no rename.

## Upstream sources

| What | Source |
|---|---|
| **Python code** (`transformer_ming_image.py`) | `diffusion/transformer.py` @ `041945f5` (Apache-2.0 header) |
| **Python code** (`padding.py`) | `diffusion/padding.py` @ `041945f5` (MIT, no header) + three constants of `inference_profile.py` lines 28-30 |
| **Model weights** | [`inclusionAI/Ming-Image-0.2-Design`](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design) @ `0d203f806e99f4979d26ea3d19f60a7bd4f2292b` (MIT) |

## What changed

- `transformer_ming_image.py`: the one import line
  `from inference_profile import LEARNED_PADDING, VALID_PADDING_MODES, ZERO_MASKED_PADDING`
  became `from .padding import LEARNED_PADDING, VALID_PADDING_MODES, ZERO_MASKED_PADDING`, and a
  "Vendored (modified)" comment block follows the licence header.
- `padding.py`: the constants `LEARNED_PADDING`, `ZERO_MASKED_PADDING`, `VALID_PADDING_MODES` are
  added (verbatim from `inference_profile.py`), and a "Vendored (modified)" comment heads the file.
- Every class and function body is byte-for-byte upstream.

## Why only the transformer?

The stock `ZImageTransformer2DModel` of diffusers 0.41.0 has learned pad tokens and one caption
stream; this class has zero-masked padding and a second, already projected caption stream
(`cap_feats_2`). The VAE (`AutoencoderKLQwenImage`, 4 input channels) and the connector
(`Qwen2Model`) are stock classes of the installed diffusers 0.41.0 and transformers 5.14.1.

## Kept on diffusers 0.41.0

| module | reason |
|---|---|
| `__init__.py` | lazy re-export of `DiffusionTransformer` (never raises at import) |
| `transformer_ming_image.py` | searched: no `DiffusionTransformer` with `cap_feats_2` / `alignment_padding_mode` in the 0.41.0 wheel; its nearest, `ZImageTransformer2DModel`, differs as above. Retire when a diffusers release ships the Ming-Image transformer |
| `padding.py` | its only consumer is `transformer_ming_image.py`; retire with it |
