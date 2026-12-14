from __future__ import annotations
from typing import Callable, Literal, Optional, Sequence

import torch

class ObservationOperator:
    """Differentiable map A from decoded data to observation space.

    fn:            callable (or nn.Module) taking (B, C, [T], H, W) and returning (B, Co, *S_obs).
    space:         "normalized" -> fn receives the decoder output as is.
                   "physical"   -> fn receives problem.denorm_data(decoder output) (must be differentiable).
    channel_names: names of the output channels (used by ManualMask(operator=...)).

    The output of fn defines observation space: mask values, `sigma_obs`, and the returned "y"
    are all in fn's output units. The mask's channels must be the first C output channels of fn.
    """

    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor],
                 space: Literal["normalized", "physical"] = "normalized",
                 channel_names: Optional[Sequence[str]] = None):
        if space not in ("normalized", "physical"):
            raise ValueError(f"space must be 'normalized' or 'physical', got {space!r}")
        self.fn, self.space = fn, space
        self.channel_names = None if channel_names is None else tuple(channel_names)

    def prepare(self, problem) -> "ObservationOperator":
        """Move an nn.Module to the problem's device and put it in eval mode."""
        if isinstance(self.fn, torch.nn.Module):
            self.fn.to(problem.device).eval()
        return self

    def __call__(self, x: torch.Tensor, problem) -> torch.Tensor:
        if self.space == "physical":
            x = problem.denorm_data(x)
        return self.fn(x)

    @torch.no_grad()
    def observe(self, x, problem):
        """Apply A to decoded *normalised* data (B, C, [T], H, W) -> numpy (B, Co, ...).
        Use it to build observation-space truth for GridMask / RandomMask."""
        self.prepare(problem)
        x = torch.as_tensor(x, dtype=torch.float32, device=problem.device)
        return self(x, problem).float().cpu().numpy()


def as_operator(A) -> Optional[ObservationOperator]:
    """None -> None, operator -> itself, bare callable -> normalized-space operator."""
    if A is None or isinstance(A, ObservationOperator):
        return A
    if callable(A):
        return ObservationOperator(A)
    raise TypeError(f"A must be None, callable or ObservationOperator, got {type(A)}")