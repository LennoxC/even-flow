"""
Long-trajectory inference by composing short model windows (score-based data
assimilation, Rozet & Louppe 2023, Algorithm 2).

For a linear flow xt = t*x1 + s*eps, the score is (t*x1_hat - xt) / s^2: affine in x1_hat with
coefficients shared by all windows. So composing x1 predictions is the same as composing scores.

The composition is done in a GuidanceProblem, so any solver that only talks to the
problem interface works unchanged.

Optional methods on the base problem, for models whose conditioning depends on which
ensemble member / time a window belongs to (forcings, static fields, timestamps):

    x1_window(xt, t, members, starts)
    decode_window(z, members, starts)
    encode_window(x, members, starts)

`members` and `starts` are 1D long tensors, one entry per window in the call;
`starts` is the first *data* frame of each window.
"""
from __future__ import annotations

from typing import Optional, Type

import torch
from torch.utils.checkpoint import checkpoint

from even_flow.guidance.config import DataConfig, GaussNewtonConfig, ModelConfig, OutputConfig, WindowConfig
from even_flow.guidance.gauss_newton import GaussNewtonSolver


def window_starts(length: int, window: int, stride: int) -> list[int]:
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)           # always cover the end
    return starts


def blend_weights(starts, window: int, length: int, mode: str) -> torch.Tensor:
    """(n_windows, window) weights; the weights covering each global frame sum to 1."""
    st = torch.tensor(starts)
    offset = torch.arange(length)[None, :] - st[:, None]          # (n, length)
    inside = (offset >= 0) & (offset < window)
    if mode == "center":
        dist = (offset.float() - (window - 1) / 2).abs().masked_fill(~inside, float("inf"))
        w = torch.zeros(len(starts), length)
        w[dist.argmin(dim=0), torch.arange(length)] = 1.0
    elif mode == "triangular":
        w = torch.minimum(offset + 1, window - offset).clamp_min(0).float() * inside
    else:
        w = inside.float()
    w = w / w.sum(dim=0, keepdim=True)
    return torch.stack([w[n, s:s + window] for n, s in enumerate(starts)])


class ComposedProblem:
    """A GuidanceProblem over `num_frames` data frames, built from a shorter-window base problem."""

    def __init__(self, base, num_frames: int, model: ModelConfig, window: WindowConfig):
        r, axis = model.temporal_compression, model.latent_time_axis
        latent_window = base.latent_shape[axis]
        if latent_window * r != model.num_frames:
            raise ValueError(f"latent time {latent_window} * compression {r} != num_frames {model.num_frames}")
        if num_frames % r:
            raise ValueError(f"trajectory length {num_frames} must be a multiple of {r}")
        if window.stride > latent_window:
            raise ValueError(f"stride {window.stride} exceeds window {latent_window}: frames would be skipped")
        latent_length = num_frames // r
        if latent_length < latent_window:
            raise ValueError("trajectory is shorter than the model window")

        self.base, self.cfg, self.device = base, window, base.device
        self.r, self.axis = r, axis
        self.latent_window, self.latent_length = latent_window, latent_length
        shape = list(base.latent_shape)
        shape[axis] = latent_length
        self.latent_shape = tuple(shape)

        starts = window_starts(latent_length, latent_window, window.stride)
        weights = blend_weights(starts, latent_window, latent_length, window.blend)
        keep = [n for n in range(len(starts)) if weights[n].any()]    # skip windows that own nothing
        self.starts = [starts[n] for n in keep]
        self.weights = weights[keep].to(self.device)
        self.data_weights = self.weights.repeat_interleave(r, dim=1)

        if hasattr(base, "encode") or hasattr(base, "encode_window"):
            self.encode = self._encode       # only advertise encode if the base can

    # ---- GuidanceProblem interface --------------------------------------------------
    def x1(self, xt, t):
        def fn(x, members, starts):
            if hasattr(self.base, "x1_window"):
                return self.base.x1_window(x, t, members, starts)
            return self.base.x1(x, t)

        ax = self.axis + 1
        return self._compose(fn, xt, in_axis=ax, out_axis=ax, in_scale=1, out_scale=1, weights=self.weights)

    def decode(self, z):
        def fn(x, members, starts):
            if hasattr(self.base, "decode_window"):
                return self.base.decode_window(x, members, starts)
            return self.base.decode(x)

        return self._compose(fn, z, in_axis=self.axis + 1, out_axis=2, in_scale=1, out_scale=self.r,
                             weights=self.data_weights)

    def _encode(self, x):
        def fn(w, members, starts):
            if hasattr(self.base, "encode_window"):
                return self.base.encode_window(w, members, starts)
            return self.base.encode(w)

        return self._compose(fn, x, in_axis=2, out_axis=self.axis + 1, in_scale=self.r, out_scale=1,
                             weights=self.weights)

    def denorm_latent(self, z):
        return self.base.denorm_latent(z)

    def denorm_data(self, x):
        return self.base.denorm_data(x)

    # ---- composition ----------------------------------------------------------------
    def _compose(self, fn, x, in_axis, out_axis, in_scale, out_scale, weights):
        """Apply fn to every window of every member and blend the results along time.

        in_scale / out_scale: input / output frames per latent frame.
        Everything is out of place so both reverse- and forward-mode AD work.
        """
        B = x.shape[0]
        jobs = [(b, n) for b in range(B) for n in range(len(self.starts))]
        size = self.cfg.model_batch_size or len(jobs)
        outputs = [None] * B

        for c in range(0, len(jobs), size):
            chunk = jobs[c:c + size]
            x_win = torch.cat([
                x[b:b + 1].narrow(in_axis, self.starts[n] * in_scale, self.latent_window * in_scale)
                for b, n in chunk])
            members = torch.tensor([b for b, _ in chunk], device=x.device)
            starts = torch.tensor([self.starts[n] * self.r for _, n in chunk], device=x.device)

            if self.cfg.checkpoint and torch.is_grad_enabled() and x_win.requires_grad:
                y = checkpoint(fn, x_win, members, starts, use_reentrant=False)
            else:                                  # includes the forward-mode JVP pass
                y = fn(x_win, members, starts)

            for j, (b, n) in enumerate(chunk):
                nz = weights[n].nonzero()
                lo, hi = int(nz[0]), int(nz[-1]) + 1
                view = [1] * y.ndim
                view[out_axis] = hi - lo
                piece = y[j:j + 1].narrow(out_axis, lo, hi - lo) * weights[n, lo:hi].view(view).to(y.dtype)
                if outputs[b] is None:
                    shape = list(piece.shape)
                    shape[out_axis] = self.latent_length * out_scale
                    outputs[b] = piece.new_zeros(shape)
                first = self.starts[n] * out_scale + lo
                index = torch.arange(first, first + hi - lo, device=x.device)
                outputs[b] = outputs[b].index_add(out_axis, index, piece)

        return torch.cat(outputs)


class TrajectorySolver:
    """Wraps a solver so it can handle trajectories longer than the model window.

    `solver_cls` must accept (problem, config=, data=, output=, **solver_kwargs) and provide
    solve(guidance_masked, mask, batch_size, mu_x, background, generator).

    batch_size always counts independent solves (ensemble members or unrelated cases).
    Windows are internal and only appear in the model's batch dimension.
    """

    def __init__(self,
                 problem,
                 model: ModelConfig,
                 data: Optional[DataConfig] = None,
                 solver: Optional[GaussNewtonConfig] = None,
                 window: Optional[WindowConfig] = None,
                 output: Optional[OutputConfig] = None,
                 solver_cls: Type = GaussNewtonSolver,
                 solver_kwargs: Optional[dict] = None):
        self.problem, self.model = problem, model
        self.data = data or DataConfig()
        self.solver_config = solver
        self.window = window or WindowConfig()
        self.output = output
        self.solver_cls, self.solver_kwargs = solver_cls, dict(solver_kwargs or {})

    def resolve_mode(self, mask) -> tuple[str, Optional[int]]:
        """-> ("independent" | "trajectory", trajectory length in data frames)."""
        W, mode = self.model.num_frames, self.window.mode
        if W is None:
            if mode == "trajectory":
                raise ValueError("trajectory mode needs ModelConfig.num_frames")
            return "independent", None
        L = self.data.trajectory_frames
        if L is None:
            if len(mask.shape) != 5:
                raise ValueError(f"Expected a (B, C, T, H, W) mask, got {tuple(mask.shape)}")
            L = mask.shape[2]
        if L < W:
            raise ValueError(f"trajectory length {L} is shorter than the model window {W}")
        if mode == "auto":
            mode = "trajectory" if L > W else "independent"
        if mode == "independent" and L != W:
            raise ValueError(f"independent mode requires length {W}, got {L}")
        return mode, L

    def solve(self, guidance_masked, mask, batch_size: int = 1, mu_x=None, background=None,
              generator: Optional[torch.Generator] = None) -> dict:
        """As solver.solve. In trajectory mode mu_x / background span the whole trajectory."""
        mode, L = self.resolve_mode(mask)
        problem = self.problem
        if mode == "trajectory":
            problem = ComposedProblem(problem, L, self.model, self.window)
        solver = self.solver_cls(problem, config=self.solver_config, data=self.data,
                                 output=self.output, **self.solver_kwargs)
        return solver.solve(guidance_masked, mask, batch_size=batch_size, mu_x=mu_x,
                            background=background, generator=generator)