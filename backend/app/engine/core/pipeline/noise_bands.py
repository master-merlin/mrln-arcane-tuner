"""Which timestep means which noise level, measured through the family's own add_noise.

Clocks differ across families: some run reversed, some take ``[0, 1]`` and others
``[0, 1000]``. A hand-kept table would drift from the code that really adds the noise,
so the fraction is measured: ``add_noise`` with latents of 0 and noise of 1 returns it.
The legal range comes from the family's declared ``validation_timestep_domain``, never
from ``sample_timesteps``, whose draws depend on the configured sampler.
"""
import functools

import torch

_END_TOLERANCE = 0.02
_CENTRE_TOLERANCE = 0.01
_GRID_POINTS = 129
_BISECTIONS = 48
# How far a measured fraction may fall back between two neighbouring timesteps and the clock still
# counts as monotone (float noise of add_noise), for every clock measured here or by noise_clock.
MONOTONE_SLACK = 1e-5
# Timesteps per add_noise call: at most _CHUNK, and at most _ELEMENTS_PER_CALL latent elements.
_CHUNK = 1024
_ELEMENTS_PER_CALL = 1 << 22


def family_label(family) -> str:
    """The family's name in a message: its definition's family id, else its ``family_name``, else
    its class."""
    definition = getattr(family, "definition", None)
    return getattr(definition, "family", None) or getattr(family, "family_name", None) or type(family).__name__


def noise_fraction_of(family, timesteps: torch.Tensor, like: torch.Tensor | None = None) -> torch.Tensor:
    """The noise fraction (0 clean, 1 pure noise) of each of ``timesteps`` on the family's clock.

    Measured through ``add_noise`` with latents of 0 and noise of 1, shaped like ``like``'s
    first item: the fraction is the item's largest value, since a frame the family pins to
    clean stays at 0. A family whose forward adds the noise itself, so that its ``add_noise``
    never runs (``validation_timestep_domain`` None), answers through its ``noise_fraction``.
    """
    flat = timesteps.reshape(-1)
    if getattr(family, "validation_timestep_domain", None) is None:
        try:
            return family.noise_fraction(flat).float().reshape(-1)
        except (AttributeError, NotImplementedError):
            pass
    reference = torch.zeros(1, 1) if like is None else like[:1]
    per_item = max(reference[0].numel(), 1)
    out = []
    for chunk in flat.split(max(1, min(_CHUNK, _ELEMENTS_PER_CALL // per_item))):
        latents = torch.zeros((chunk.shape[0], *reference.shape[1:]), dtype=reference.dtype, device=reference.device)
        noisy = family.add_noise(latents, torch.ones_like(latents), chunk.to(reference.device))
        out.append(noisy.reshape(chunk.shape[0], -1).amax(dim=1).float())
    return torch.cat(out) if out else torch.zeros(0)


def measure_fractions(family, timesteps: torch.Tensor, like: torch.Tensor | None) -> torch.Tensor:
    """:func:`noise_fraction_of`, measured in float32 with autocast off and no graph, as float64
    on the CPU."""
    reference = None if like is None else like[:1].detach().to(torch.float32)
    device = torch.device("cpu") if reference is None else reference.device
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        return noise_fraction_of(family, timesteps, reference).detach().to("cpu", torch.float64)


def check_monotone(fractions: torch.Tensor, what: str) -> bool:
    """Whether ``fractions`` (measured along a rising timestep grid) rise; raises ``ValueError``
    naming ``what`` when they are not monotone either way, beyond :data:`MONOTONE_SLACK`."""
    rising = bool(fractions[-1] >= fractions[0])
    ordered = fractions if rising else fractions.flip(0)
    falls = (ordered[1:] - ordered[:-1]) < -MONOTONE_SLACK
    if bool(falls.any()):
        where = int(torch.nonzero(falls)[0])
        raise ValueError(
            f"{what} is not monotone in noise fraction: it goes from {float(ordered[where]):.5f} "
            f"back to {float(ordered[where + 1]):.5f}"
        )
    return rising


def band_edges(count: int) -> torch.Tensor:
    """The ``count + 1`` edges of ``count`` bands of equal width in noise fraction, from 0 to 1."""
    return torch.arange(count + 1, dtype=torch.float64) / count


def band_centres(count: int) -> torch.Tensor:
    """The centres of ``count`` bands of equal width in noise fraction, from 0 to 1.

    Stored runs compare their centres exactly, so the formula stays as they were written with
    (the midpoints of :func:`band_edges` differ from it by an ulp for some counts).
    """
    return (torch.arange(count, dtype=torch.float64) + 0.5) / count


@functools.lru_cache(maxsize=16)
def _inner_edges(count: int, device: torch.device) -> torch.Tensor:
    return band_edges(count)[1:-1].to(device)


def band_index(fractions: torch.Tensor, count: int) -> torch.Tensor:
    """The band of :func:`band_edges` each noise fraction lies in, on the fractions' device.

    A fraction on an inner edge belongs to the band above it; 1.0 belongs to the last band.
    """
    return torch.bucketize(fractions.double(), _inner_edges(int(count), fractions.device), right=True)


def band_shares(fractions: torch.Tensor, count: int) -> list[float]:
    """The share of ``fractions`` in each of ``count`` bands of :func:`band_edges`.

    A fraction on an inner edge belongs to the band above it; 1.0 belongs to the last band.
    An empty input, a NaN or a value outside ``[0, 1]`` raises ``ValueError``.
    """
    flat = fractions.reshape(-1).double()
    if flat.numel() == 0:
        raise ValueError("No noise fractions to share out over the bands.")
    if torch.isnan(flat).any():
        raise ValueError("A noise fraction is NaN.")
    if (flat < 0).any() or (flat > 1).any():
        raise ValueError(
            f"A noise fraction lies outside [0, 1]: from {float(flat.min()):.4f} to {float(flat.max()):.4f}."
        )
    counts = torch.bincount(band_index(flat, count), minlength=count)
    return (counts.double() / flat.numel()).tolist()


def timesteps_for_bands(family, count: int, like: torch.Tensor | None = None) -> torch.Tensor:
    """The family's timestep for each band centre, in order of rising noise.

    ``like`` gives the shape, device and dtype of the family's prepared latents; a
    family's ``add_noise`` may depend on them. A frame the family pins to clean stays
    at 0, so the fraction is the largest value in the result.
    """
    name = family_label(family)
    domain = getattr(family, "validation_timestep_domain", None)
    if domain is None:
        raise ValueError(f"Validation is unavailable for the {name} family in this version.")

    def fraction(timestep: torch.Tensor) -> float:
        return float(noise_fraction_of(family, timestep, like))

    low, high = float(domain[0]), float(domain[1])
    if getattr(family, "discrete_timesteps", False):
        return _whole_steps_for_bands(family, name, domain, count, like)
    grid = torch.linspace(low, high, _GRID_POINTS, dtype=torch.float32)
    measured = [fraction(t) for t in grid]

    rising = measured[-1] >= measured[0]
    ordered = measured if rising else measured[::-1]
    steps_ok = all(b >= a - MONOTONE_SLACK for a, b in zip(ordered, ordered[1:]))
    if not steps_ok or ordered[0] > _END_TOLERANCE or ordered[-1] < 1.0 - _END_TOLERANCE:
        raise ValueError(
            f"Validation is unavailable for the {name} family: add_noise over {domain} "
            f"goes from {measured[0]:.3f} to {measured[-1]:.3f}, not monotonically from "
            "0 to 1 in noise fraction."
        )

    found = []
    for centre in band_centres(count).tolist():
        a, b = (low, high) if rising else (high, low)
        for _ in range(_BISECTIONS):
            middle = (a + b) / 2.0
            if fraction(torch.tensor(middle, dtype=torch.float32)) < centre:
                a = middle
            else:
                b = middle
        timestep = (a + b) / 2.0
        reached = fraction(torch.tensor(timestep, dtype=torch.float32))
        if abs(reached - centre) > _CENTRE_TOLERANCE:
            raise ValueError(
                f"Validation is unavailable for the {name} family: the nearest timestep "
                f"to noise fraction {centre:.3f} reaches {reached:.3f}."
            )
        found.append(timestep)
    return torch.tensor(found, dtype=torch.float32)


def _whole_steps_for_bands(family, name: str, domain, count: int, like: torch.Tensor | None) -> torch.Tensor:
    """For a discrete clock: the whole step (long) whose noise fraction is nearest each centre, as
    the training clock (``noise_clock.NoiseClock``) picks it, so validation and a noise sampler's
    draws land on the same steps.

    The clock's ends need not reach 0 and 1 (DDPM's step 0 is at 0.029): each centre is checked on
    its own, and one no step reaches is refused by name."""
    from app.engine.strategies.noise_clock import NoiseClock

    try:
        clock = NoiseClock.measure(family, like, domain=domain)
    except ValueError as exc:
        raise ValueError(f"Validation is unavailable for the {name} family: {exc}") from None
    centres = band_centres(count)
    steps = clock.timesteps_for(centres.to(torch.float32))
    reached = clock.fractions_of(steps).to(torch.float64)
    for centre, got in zip(centres.tolist(), reached.tolist()):
        if abs(got - centre) > _CENTRE_TOLERANCE:
            raise ValueError(
                f"Validation is unavailable for the {name} family: the nearest timestep "
                f"to noise fraction {centre:.3f} reaches {got:.3f}."
            )
    return steps.cpu()
