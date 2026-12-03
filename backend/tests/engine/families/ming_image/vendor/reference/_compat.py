"""Import shims that let the verbatim reference files import under transformers 5.14.1.

Test-only. Nothing here changes a math line of the reference; it only supplies two names that
transformers 5.14.1 no longer exports (see README.md, "Changed lines").
"""

from __future__ import annotations

import torch
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS as _ROPE_INIT_FUNCTIONS


def is_torch_fx_available() -> bool:
    """transformers 5 dropped this probe; the reference only uses it to wrap a mask helper for
    torch.fx tracing, which no test traces."""
    return False


def _compute_default_rope_parameters(config=None, device=None, seq_len=None, **rope_kwargs):
    """transformers 4.53's ``ROPE_INIT_FUNCTIONS["default"]`` (the version the checkpoint names,
    ``transformers_version 4.53.0.dev0``), copied; transformers 5 moved the default into each model
    class and dropped the ``"default"`` key."""
    base = config.rope_theta
    partial_rotary_factor = config.partial_rotary_factor if hasattr(config, "partial_rotary_factor") else 1.0
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)

    attention_factor = 1.0  # Unused in this type of RoPE

    # Compute the inverse frequencies
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, attention_factor


# A copy, never the transformers registry itself: the reference reads "default" from it.
ROPE_INIT_FUNCTIONS = {**_ROPE_INIT_FUNCTIONS, "default": _compute_default_rope_parameters}
