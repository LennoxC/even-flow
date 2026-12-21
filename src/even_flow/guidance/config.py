"""Configuration objects for guided samplers.

Per-run inputs (guidance, mask, batch_size, mu_x, background, generator) stay as
arguments to `solve`; everything else lives here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional, Sequence, Union

import torch

from even_flow.guidance.diagnostics_store import DiagnosticsStore


@dataclass
class ModelConfig:
    """Shape information about the flow model that `latent_shape` alone does not give.

    num_frames:           data frames per model call. None for models with no time dimension.
    latent_time_axis:     position of time in `problem.latent_shape` (no batch axis), e.g. 1 for (C, T, H, W).
    temporal_compression: data frames per latent frame. Only non-causal T = r * T_latent is supported.
    """
    num_frames: Optional[int] = None
    latent_time_axis: int = 1
    temporal_compression: int = 1


@dataclass
class DataConfig:
    """How the observations relate to the model output.

    A:                 None, callable / nn.Module, or ObservationOperator.
    sigma_obs/sigma_A: scalar, or one entry per observation of a single mask element.
    trajectory_frames: data frames in the solved trajectory. None = mask.shape[2].
                       Set this if A changes the time length (e.g. daily means).
    """
    A: Optional[Callable] = None
    sigma_obs: Union[float, torch.Tensor] = 0.05
    sigma_A: Union[float, torch.Tensor] = 0.0
    trajectory_frames: Optional[int] = None
    sigma_bg: Optional[Union[float, torch.Tensor]] = None


@dataclass
class GaussNewtonConfig:
    num_steps: int = 50
    strength: float = 1.0
    solve_method: Literal["cg", "inv"] = "cg"
    prior_scale: float = 1.0
    kappa: float = 0.0
    robust_nu: Optional[float] = None
    gn_iters: int = 1
    final_gn_iters: int = 2
    eta: float = 0.0
    cg_iters: int = 8
    cg_tol: float = 1e-4
    jacobian_chunk: int = 512          # "inv" only
    max_step_frac: Optional[float] = None
    verbose: bool = False

    def __post_init__(self):
        if self.solve_method not in ("cg", "inv"):
            raise ValueError(f"solve_method must be 'cg' or 'inv', got {self.solve_method!r}")
        if not 0 < self.strength <= 1:
            raise ValueError("strength must be in (0, 1]")


@dataclass
class OutputConfig:
    returns: Sequence[str] = ("z", "x")
    unnorm_solve: bool = True


@dataclass
class WindowConfig:
    """Composition of short model windows into long trajectories (SDA, Algorithm 2).

    mode:   "auto"        -> trajectory if the mask is longer than the model window, else independent.
            "independent" -> each batch member is one unrelated model-length solve.
            "trajectory"  -> each batch member is one long trajectory built from overlapping windows.
    stride: latent frames between window starts. 1 = SDA exactly; larger is cheaper.
    blend:  "center"     -> each frame comes from the window where it is most central (SDA).
            "triangular" -> centre-weighted average of all covering windows.
            "uniform"    -> plain average of all covering windows.
    model_batch_size: windows per model call (per GPU). None = all at once.
    checkpoint:       checkpoint each window call on the reverse-mode pass (saves memory,
                      costs compute). Intended for solve_method="cg".
    multi_gpu:        use all visible CUDA GPUs when available.
    devices:          optional subset of CUDA devices (e.g. [0, 1] or ["cuda:0", "cuda:2"]);
                      None = all visible GPUs. The problem's own device is always included first.
    """
    mode: Literal["auto", "independent", "trajectory"] = "auto"
    stride: int = 1
    blend: Literal["center", "triangular", "uniform"] = "center"
    model_batch_size: Optional[int] = 4
    checkpoint: bool = False
    multi_gpu: bool = True
    devices: Optional[Sequence[Union[str, int, torch.device]]] = None

    def __post_init__(self):
        if self.mode not in ("auto", "independent", "trajectory"):
            raise ValueError(f"Unknown mode {self.mode!r}")
        if self.blend not in ("center", "triangular", "uniform"):
            raise ValueError(f"Unknown blend {self.blend!r}")
        if self.stride < 1:
            raise ValueError("stride must be >= 1")
        if self.model_batch_size is not None and self.model_batch_size < 1:
            raise ValueError("model_batch_size must be >= 1 or None")
        if self.devices is not None and len(self.devices) == 0:
            raise ValueError("devices cannot be empty; pass None for auto or multi_gpu=False")


@dataclass
class DiagnosticsConfig:
    """steps: executed-step indices (negative allowed).
    sink: None (in memory), a path (new store), or an open DiagnosticsStore (caller closes)."""
    steps: Sequence[int] = (-1,)
    obs: Optional[Sequence[int]] = None
    max_obs: int = 3
    space: Literal["normalized", "physical"] = "normalized"
    pool: int = 1
    sink: Optional[Union[DiagnosticsStore, str, Path]] = None
    empty_cache: bool = True
    fd_eps: float = 1e-3