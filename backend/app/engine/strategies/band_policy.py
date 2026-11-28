"""The band policy: how often a band-table sampler draws from each validation band.

One probability per band of the validation band grid, in band order from clean to noisy, and a
version that names it. A band-table sampler reads the policy set on it between optimizer steps;
a new version takes effect at the next optimizer step. Torch-free, so a process that only
produces policies reads and writes the same shape the sampler does.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SUM_TOLERANCE = 1e-6


@dataclass(frozen=True)
class BandPolicy:
    version: int
    probabilities: tuple[float, ...]

    def validate(self, band_count: int, floor: float) -> None:
        """Raise ``ValueError`` unless this policy is a usable draw over ``band_count`` bands."""
        values = self.probabilities
        if len(values) != band_count:
            raise ValueError(
                f"band policy {self.version} has {len(values)} probabilities; the band grid has {band_count}"
            )
        for index, value in enumerate(values):
            if not math.isfinite(value):
                raise ValueError(f"band policy {self.version}: band {index} is not finite ({value})")
            if value < floor:
                raise ValueError(
                    f"band policy {self.version}: band {index} is {value}, below the floor {floor}"
                )
        total = math.fsum(values)
        if abs(total - 1.0) > SUM_TOLERANCE:
            raise ValueError(f"band policy {self.version}: the probabilities sum to {total}, not 1")

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "probabilities": list(self.probabilities)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BandPolicy:
        for key in ("version", "probabilities"):
            if key not in data:
                raise ValueError(f"band policy has no {key!r}")
        version = data["version"]
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError(f"band policy version must be an int, not {version!r}")
        probabilities = data["probabilities"]
        if not isinstance(probabilities, list):
            raise ValueError(f"band policy probabilities must be a list, not {type(probabilities).__name__}")
        return cls(version, tuple(float(value) for value in probabilities))
