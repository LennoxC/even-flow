from __future__ import annotations
from typing import Callable, Optional, Sequence

import torch


def schedule_steps(num_steps: int, strength: float = 1.0) -> range:
    """Step indices, highest noise first. `num_steps` is the resolution of the full 0->1 schedule;
    `strength` is the starting noise level (1 = from pure noise, 0.4 = start ~40% of the way down)."""
    if not 0.0 < strength <= 1.0:
        raise ValueError(f"strength must be in (0, 1], got {strength}")
    n_run = max(1, int(round(strength * num_steps)))
    return range(n_run - 1, -1, -1)       # strength=1 == reversed(range(num_steps))


def _to_batch(x: torch.Tensor, shape, name: str) -> torch.Tensor:
    x = x.detach()
    if x.ndim == len(shape) - 1:
        x = x.unsqueeze(0)
    if tuple(x.shape[1:]) != tuple(shape[1:]):
        raise ValueError(f"{name} has shape {tuple(x.shape)}, expected (B, *{tuple(shape[1:])})")
    if x.shape[0] == shape[0]:
        return x
    if x.shape[0] == 1:
        return x.expand(shape).clone()
    raise ValueError(f"{name} batch {x.shape[0]} incompatible with batch_size={shape[0]}")


def initial_state(problem, batch_size: int, mu_x=None, background=None,
                  strength: float = 1.0, generator: Optional[torch.Generator] = None):
    """Returns (mu_x, e_hat), both (B, *latent_shape), normalised latent space.
    The first sampler step forms xt = t*mu_x + s*e_hat, i.e. re-noises mu_x to level s."""
    device = problem.device
    shape = (batch_size, *problem.latent_shape)
    if mu_x is not None and background is not None:
        raise ValueError("Pass either mu_x (normalised latent) or background (normalised data), not both")
    if background is not None:
        if not hasattr(problem, "encode"):
            raise AttributeError("background= needs problem.encode(x) (see EncodableProblem). "
                                 "Alternatively pass the already-encoded normalised latent as mu_x.")
        with torch.no_grad():
            mu_x = problem.encode(torch.as_tensor(background, dtype=torch.float32, device=device))
    if mu_x is None:
        if strength < 1.0:
            raise ValueError("strength < 1 warm-starts from a background state: pass mu_x or background")
        mu_x = torch.randn(shape, device=device, generator=generator)
    else:
        mu_x = _to_batch(torch.as_tensor(mu_x, dtype=torch.float32, device=device), shape, "mu_x")
    e_hat = torch.randn(shape, device=device, generator=generator)
    return mu_x, e_hat


def package_outputs(problem, mu_x, returns: Sequence[str], unnorm_solve: bool,
                    observe: Optional[Callable] = None) -> dict:
    """"z": denormalised latent. "x": decoded data (denormalised if unnorm_solve).
    "y": observation-space prediction (A applied to the normalised decoded data)."""
    out = {}
    if "z" in returns:
        out["z"] = problem.denorm_latent(mu_x)
    if "x" in returns or "y" in returns:
        with torch.no_grad():
            dec = problem.decode(mu_x)
            if "y" in returns:
                out["y"] = observe(dec) if observe is not None else dec
            if "x" in returns:
                out["x"] = problem.denorm_data(dec) if unnorm_solve else dec
    return out