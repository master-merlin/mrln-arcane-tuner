# Pinned reference copy (test-only parity oracle)

Verbatim copies of the Ming-Image reference inference code, used only by the parity tests in
`backend/tests/engine/families/ming_image/` to check the product's port numerically. Product code
never imports anything here.

Source: GitHub [inclusionAI/Ming-Image](https://github.com/inclusionAI/Ming-Image) at commit
`041945f5c36d20cbf0fc6debc0a810a747e19644`. The repository is MIT (Copyright (c) 2026 inclusionAI);
`modeling_bailing_moe_v2.py` carries its own Apache-2.0 header (Antgroup and The HuggingFace Inc.
team), kept unchanged.

| file | upstream file | licence |
|---|---|---|
| `modeling_bailing_moe_v2.py` | `modeling_bailing_moe_v2.py` | Apache-2.0 (file header) |
| `configuration_bailing_moe_v2.py` | `configuration_bailing_moe_v2.py` | MIT (repository) |
| `modeling_utils.py` | `modeling_utils.py` | MIT (repository) |
| `reference_encode.py` | excerpt of `modeling_bailingmm2.py`, line ranges in its header | MIT (repository) |
| `pipeline.py` | `diffusion/pipeline.py` | Apache-2.0 (file header) |
| `reference_sample.py` | excerpt of `diffusion/generator.py`, line ranges in its header | MIT (repository) |
| `_compat.py` | not upstream: import shims for transformers 5.14.1 | this project |

## Changed lines

Only import lines changed, so the files import under transformers 5.14.1 as a package; no math
line changed. In `modeling_bailing_moe_v2.py`:

| line | upstream | here | why |
|---|---|---|---|
| 52 | `from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update` | `from transformers.modeling_rope_utils import dynamic_rope_update; from ._compat import ROPE_INIT_FUNCTIONS` | transformers 5 dropped the `"default"` key; `_compat` adds transformers 4.53's default function to a copy of the registry |
| 63 | `from transformers.utils.import_utils import is_torch_fx_available` | `from ._compat import is_torch_fx_available` | transformers 5 dropped the probe (only used for torch.fx tracing) |
| 64 | `from configuration_bailing_moe_v2 import BailingMoeV2Config` | `from .configuration_bailing_moe_v2 import BailingMoeV2Config` | package-relative |
| 66 | `from modeling_utils import patch_continuous_features, build_modality_mask` | `from .modeling_utils import patch_continuous_features, build_modality_mask` | package-relative |

`configuration_bailing_moe_v2.py` and `modeling_utils.py` are byte-for-byte upstream.

In `pipeline.py` one import line changed, so the reference runs on the same transformer class the
product vendors (`vendor/transformer_ming_image.py`, upstream `diffusion/transformer.py` verbatim but
for its own import line):

| line | upstream | here |
|---|---|---|
| 30 | `from .transformer import DiffusionTransformer` | `from app.engine.models.families.ming_image.vendor.transformer_ming_image import DiffusionTransformer` |
