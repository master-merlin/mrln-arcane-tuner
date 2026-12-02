"""Vendored Ming-Image DiT (inclusionAI/Ming-Image @ 041945f5). See README.md for upstream + licence.

``DiffusionTransformer`` is re-exported LAZILY (PEP 562): importing this package never imports torch
or diffusers, so it can never raise at import (ARCHITECTURE D1); a failure surfaces at first use.
"""

__all__ = ["DiffusionTransformer"]


def __getattr__(name: str):
    if name == "DiffusionTransformer":
        from .transformer_ming_image import DiffusionTransformer

        return DiffusionTransformer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
