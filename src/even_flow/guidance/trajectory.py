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

When multiple CUDA GPUs are available (and WindowConfig.multi_gpu=True), window evaluations
in ComposedProblem (and batch members in independent mode via DataParallelProblem) are
distributed across GPUs while keeping solver state, observation operators, and diagnostics on
the primary device.
"""
from __future__ import annotations

import copy
import io
import logging
import types
from contextlib import nullcontext
from typing import Any, Optional, Sequence, Type, Union

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from even_flow.guidance.config import DataConfig, GaussNewtonConfig, ModelConfig, OutputConfig, WindowConfig
from even_flow.guidance.gauss_newton import GaussNewtonSolver

_UNSET = object()
_SKIP_CLONE_MODULES = (
    "logging", "threading", "multiprocessing", "concurrent",
    "io", "os", "pathlib", "sqlite3", "h5py", "zarr", "netCDF4",
)


# --------------------------------------------------------------------------- #
# Multi-GPU helpers
# --------------------------------------------------------------------------- #
def _canonical_device(device: Union[str, torch.device]) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _device_ctx(dev: torch.device):
    return torch.cuda.device(dev) if dev.type == "cuda" else nullcontext()


def resolve_devices(primary: Union[str, torch.device],
                    devices: Optional[Sequence[Union[str, int, torch.device]]] = None,
                    multi_gpu: bool = True) -> list[torch.device]:
    """Return ordered list of devices starting with `primary`."""
    prim = _canonical_device(primary)
    if prim.type != "cuda" or not multi_gpu or not torch.cuda.is_available():
        return [prim]
    n_avail = torch.cuda.device_count()
    if n_avail <= 1:
        return [prim]
    if devices is None:
        others = [torch.device("cuda", i) for i in range(n_avail) if i != prim.index]
        return [prim] + others

    out = [prim]
    for d in devices:
        dev = torch.device("cuda", d) if isinstance(d, int) else _canonical_device(d)
        if dev.type != "cuda":
            raise ValueError(f"Expected CUDA device in devices, got {d!r}")
        if not 0 <= dev.index < n_avail:
            raise ValueError(f"CUDA device {dev} out of range for {n_avail} visible GPUs")
        if dev not in out:
            out.append(dev)
    return out


def _clone_to_device(obj: Any, src_device: torch.device, target_device: torch.device, memo: dict) -> Any:
    """Deep-copy `obj` while moving tensors/devices matching `src_device` directly to `target_device`."""
    oid = id(obj)
    if oid in memo:
        return memo[oid][1]

    if obj is None or isinstance(obj, (bool, int, float, complex, str, bytes, range, slice, torch.Size)):
        return obj
    if isinstance(obj, (type, types.ModuleType, types.FunctionType, types.MethodType,
                        types.BuiltinFunctionType, np.ndarray, np.generic,
                        torch.dtype, torch.layout, torch.memory_format, torch.Generator,
                        io.IOBase, logging.Logger)):
        return obj
    if isinstance(obj, torch.device):
        return target_device if _canonical_device(obj) == src_device else obj
    if isinstance(obj, torch.nn.Parameter):
        data = obj.data.to(target_device) if _canonical_device(obj.device) == src_device else obj.data
        cloned = torch.nn.Parameter(data, requires_grad=obj.requires_grad)
        memo[oid] = (obj, cloned)
        return cloned
    if isinstance(obj, torch.Tensor):
        if _canonical_device(obj.device) == src_device:
            cloned = obj.detach().to(target_device)
            if obj.requires_grad:
                cloned = cloned.requires_grad_(True)
        else:
            cloned = obj
        memo[oid] = (obj, cloned)
        return cloned
    if isinstance(obj, torch.jit.ScriptModule):
        cloned = copy.deepcopy(obj).to(target_device)
        memo[oid] = (obj, cloned)
        return cloned
    if isinstance(obj, list):
        cloned = []
        memo[oid] = (obj, cloned)
        cloned.extend(_clone_to_device(x, src_device, target_device, memo) for x in obj)
        return cloned
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            cloned = type(obj)(*(_clone_to_device(x, src_device, target_device, memo) for x in obj))
        else:
            cloned = tuple(_clone_to_device(x, src_device, target_device, memo) for x in obj)
        memo[oid] = (obj, cloned)
        return cloned
    if isinstance(obj, dict):
        cloned = copy.copy(obj)
        cloned.clear()
        memo[oid] = (obj, cloned)
        for k, v in obj.items():
            cloned[k] = _clone_to_device(v, src_device, target_device, memo)
        return cloned
    if isinstance(obj, set):
        cloned = set()
        memo[oid] = (obj, cloned)
        cloned.update(_clone_to_device(x, src_device, target_device, memo) for x in obj)
        return cloned

    mod_root = getattr(type(obj), "__module__", "").split(".")[0]
    if mod_root in _SKIP_CLONE_MODULES:
        return obj

    if hasattr(obj, "__dict__"):
        try:
            cloned = copy.copy(obj)
        except Exception:
            return obj
        memo[oid] = (obj, cloned)
        for k, v in obj.__dict__.items():
            if k == "device" and isinstance(v, (str, torch.device)):
                try:
                    if _canonical_device(v) == src_device:
                        val = str(target_device) if isinstance(v, str) else target_device
                        object.__setattr__(cloned, k, val)
                        continue
                except RuntimeError:
                    pass
            object.__setattr__(cloned, k, _clone_to_device(v, src_device, target_device, memo))
        return cloned

    return obj


def _replicate_problem(base: Any, src_device: torch.device, target_device: torch.device) -> Any:
    if target_device == src_device:
        return base
    if hasattr(base, "replicate") and callable(base.replicate):
        return base.replicate(target_device)
    return _clone_to_device(base, src_device, target_device, {})


def _split_into_waves(items: list, n_devices: int, max_per_device: Optional[int]) -> list[list[list]]:
    """Partition `items` into sequential waves; each wave has <= n_devices balanced chunks,
    each chunk of length <= max_per_device (if set)."""
    if not items:
        return []
    if n_devices == 1:
        step = max_per_device or len(items)
        return [[items[i:i + step]] for i in range(0, len(items), step)]
    wave_cap = n_devices * max_per_device if max_per_device is not None else len(items)
    waves = []
    for i in range(0, len(items), wave_cap):
        wave = items[i:i + wave_cap]
        k = min(n_devices, len(wave))
        q, rem = divmod(len(wave), k)
        chunks, off = [], 0
        for g in range(k):
            sz = q + (1 if g < rem else 0)
            chunks.append(wave[off:off + sz])
            off += sz
        waves.append(chunks)
    return waves


# --------------------------------------------------------------------------- #
# Batch-parallel wrapper (for independent mode or standalone use)
# --------------------------------------------------------------------------- #
class DataParallelProblem:
    """Wraps a GuidanceProblem to split batch members across multiple GPUs."""

    def __init__(self,
                 base,
                 devices: Optional[Sequence[Union[str, int, torch.device]]] = None,
                 model_batch_size: Optional[int] = None,
                 multi_gpu: bool = True):
        if isinstance(base, DataParallelProblem):
            base = base.base
        self.base = base
        self.device = base.device
        self.latent_shape = base.latent_shape
        self.model_batch_size = model_batch_size
        self._src_device = _canonical_device(base.device)
        self._devices = resolve_devices(base.device, devices, multi_gpu=multi_gpu)
        self._replicas: dict[torch.device, Any] = {self._src_device: base}
        if hasattr(base, "encode"):
            self.encode = self._encode

    def __getattr__(self, name: str):
        return getattr(self.base, name)

    def _ensure_replicas(self, devices: list[torch.device]) -> None:
        for dev in devices:
            if dev not in self._replicas:
                self._replicas[dev] = _replicate_problem(self.base, self._src_device, dev)

    def x1(self, xt: torch.Tensor, t) -> torch.Tensor:
        return self._scatter_apply(lambda p, x_c, t_c: p.x1(x_c, t_c), xt, t=t)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self._scatter_apply(lambda p, z_c: p.decode(z_c), z)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._scatter_apply(lambda p, x_c: p.encode(x_c), x)

    def denorm_latent(self, z: torch.Tensor) -> torch.Tensor:
        return self.base.denorm_latent(z)

    def denorm_data(self, x: torch.Tensor) -> torch.Tensor:
        return self.base.denorm_data(x)

    def _scatter_apply(self, fn, x: torch.Tensor, t=_UNSET) -> torch.Tensor:
        B = x.shape[0]
        x_dev = _canonical_device(x.device)
        if B <= 1 or len(self._devices) <= 1 or x_dev.type != "cuda":
            return fn(self.base, x) if t is _UNSET else fn(self.base, x, t)

        devices = self._devices[:min(len(self._devices), B)]
        self._ensure_replicas(devices)

        t_batched = (t is not _UNSET and isinstance(t, torch.Tensor)
                     and t.ndim >= 1 and t.shape[0] == B)
        t_by_dev: dict[torch.device, Any] = {}
        if t is not _UNSET and not t_batched:
            for dev in devices:
                if isinstance(t, torch.Tensor) and _canonical_device(t.device) != dev:
                    t_by_dev[dev] = t.to(dev, non_blocking=True)
                else:
                    t_by_dev[dev] = t

        waves = _split_into_waves(list(range(B)), len(devices), self.model_batch_size)
        out_chunks = []

        for wave in waves:
            # Launch remote GPUs before x_dev so x_dev doesn't block remote transfers/launches.
            assignments = [(g, devices[g], chunk) for g, chunk in enumerate(wave)]
            assignments.sort(key=lambda item: item[1] == x_dev)

            wave_out: list[Optional[torch.Tensor]] = [None] * len(wave)
            for g, dev, chunk in assignments:
                s, e = chunk[0], chunk[-1] + 1
                x_c = x[s:e] if dev == x_dev else x[s:e].to(dev, non_blocking=True)
                prob = self._replicas[dev]
                with _device_ctx(dev):
                    if t is _UNSET:
                        y_c = fn(prob, x_c)
                    elif t_batched:
                        t_c = t[s:e] if _canonical_device(t.device) == dev else t[s:e].to(dev, non_blocking=True)
                        y_c = fn(prob, x_c, t_c)
                    else:
                        y_c = fn(prob, x_c, t_by_dev[dev])
                if dev != x_dev:
                    y_c = y_c.to(x_dev, non_blocking=True)
                wave_out[g] = y_c
            out_chunks.extend(wave_out)

        return torch.cat(out_chunks, dim=0)


# --------------------------------------------------------------------------- #
# Window composition
# --------------------------------------------------------------------------- #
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


def _precompute_spans(
    weights: torch.Tensor, src_device: torch.device,
) -> list[tuple[int, int, dict[torch.device, torch.Tensor]]]:
    spans = []
    for n in range(weights.shape[0]):
        nz = weights[n].nonzero()
        lo, hi = int(nz[0]), int(nz[-1]) + 1
        spans.append((lo, hi, {src_device: weights[n, lo:hi]}))
    return spans


def _run_window_fn(prob, dev: torch.device, fn, x_win, members, starts, *extra):
    with _device_ctx(dev):
        return fn(prob, x_win, members, starts, *extra)


class ComposedProblem:
    """A GuidanceProblem over `num_frames` data frames, built from a shorter-window base problem."""

    def __init__(self, base, num_frames: int, model: ModelConfig, window: WindowConfig):
        if isinstance(base, DataParallelProblem):
            base = base.base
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
        self._src_device = _canonical_device(base.device)
        self._devices = resolve_devices(base.device, window.devices, multi_gpu=window.multi_gpu)
        self._replicas: dict[torch.device, Any] = {self._src_device: base}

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
        self._latent_spans = _precompute_spans(self.weights, self._src_device)
        self._data_spans = _precompute_spans(self.data_weights, self._src_device)

        if hasattr(base, "encode") or hasattr(base, "encode_window"):
            self.encode = self._encode       # only advertise encode if the base can

    def _ensure_replicas(self, devices: list[torch.device]) -> None:
        for dev in devices:
            if dev not in self._replicas:
                self._replicas[dev] = _replicate_problem(self.base, self._src_device, dev)
            for _, _, w_map in self._latent_spans:
                if dev not in w_map:
                    w_map[dev] = w_map[self._src_device].to(dev, non_blocking=True)
            for _, _, w_map in self._data_spans:
                if dev not in w_map:
                    w_map[dev] = w_map[self._src_device].to(dev, non_blocking=True)

    # ---- GuidanceProblem interface --------------------------------------------------
    def x1(self, xt, t):
        def fn(prob, x, members, starts, t_d):
            if hasattr(prob, "x1_window"):
                return prob.x1_window(x, t_d, members, starts)
            return prob.x1(x, t_d)

        ax = self.axis + 1
        return self._compose(fn, xt, in_axis=ax, out_axis=ax, in_scale=1, out_scale=1,
                             spans=self._latent_spans, extra=(t,))

    def decode(self, z):
        def fn(prob, x, members, starts):
            if hasattr(prob, "decode_window"):
                return prob.decode_window(x, members, starts)
            return prob.decode(x)

        return self._compose(fn, z, in_axis=self.axis + 1, out_axis=2, in_scale=1, out_scale=self.r,
                             spans=self._data_spans)

    def _encode(self, x):
        def fn(prob, w, members, starts):
            if hasattr(prob, "encode_window"):
                return prob.encode_window(w, members, starts)
            return prob.encode(w)

        return self._compose(fn, x, in_axis=2, out_axis=self.axis + 1, in_scale=self.r, out_scale=1,
                             spans=self._latent_spans)

    def denorm_latent(self, z):
        return self.base.denorm_latent(z)

    def denorm_data(self, x):
        return self.base.denorm_data(x)

    # ---- composition ----------------------------------------------------------------
    def _compose(self, fn, x, in_axis, out_axis, in_scale, out_scale, spans, extra=()):
        """Apply fn to every window of every member across available GPUs and blend along time.

        in_scale / out_scale: input / output frames per latent frame.
        Everything is out of place so both reverse- and forward-mode AD work.
        """
        B = x.shape[0]
        x_dev = _canonical_device(x.device)
        jobs = [(b, n) for b in range(B) for n in range(len(self.starts))]
        devices = self._devices if (len(jobs) > 1 and x_dev.type == "cuda") else [self._src_device]
        if len(devices) > 1:
            self._ensure_replicas(devices[:min(len(devices), len(jobs))])

        outputs = [None] * B
        waves = _split_into_waves(jobs, len(devices), self.cfg.model_batch_size)
        extra_by_dev: dict[torch.device, tuple] = {}

        for wave in waves:
            # Launch remote GPUs before x_dev so x_dev doesn't block remote input copies.
            assignments = list(zip(devices[:len(wave)], wave))
            assignments.sort(key=lambda pair: pair[0] == x_dev)

            pending = []
            for dev, chunk in assignments:
                x_win = torch.cat([
                    x[b:b + 1].narrow(in_axis, self.starts[n] * in_scale, self.latent_window * in_scale)
                    for b, n in chunk
                ])
                if dev != x_dev:
                    x_win = x_win.to(dev, non_blocking=True)
                if dev not in extra_by_dev:
                    extra_by_dev[dev] = tuple(
                        e.to(dev, non_blocking=True)
                        if (isinstance(e, torch.Tensor) and _canonical_device(e.device) != dev)
                        else e
                        for e in extra
                    )
                members = torch.tensor([b for b, _ in chunk], device=dev)
                starts = torch.tensor([self.starts[n] * self.r for _, n in chunk], device=dev)
                prob = self._replicas[dev]
                extra_d = extra_by_dev[dev]

                if self.cfg.checkpoint and torch.is_grad_enabled() and x_win.requires_grad:
                    y = checkpoint(_run_window_fn, prob, dev, fn, x_win, members, starts, *extra_d,
                                   use_reentrant=False)
                else:                                  # includes the forward-mode JVP pass
                    y = _run_window_fn(prob, dev, fn, x_win, members, starts, *extra_d)

                # Slice to owned frames on `dev` before copying back to x_dev.
                for j, (b, n) in enumerate(chunk):
                    lo, hi, w_map = spans[n]
                    view = [1] * y.ndim
                    view[out_axis] = hi - lo
                    w_dev = w_map[dev].view(view).to(y.dtype)
                    with _device_ctx(dev):
                        piece = y[j:j + 1].narrow(out_axis, lo, hi - lo) * w_dev
                    if dev != x_dev:
                        piece = piece.to(x_dev, non_blocking=True)
                    pending.append((b, n, lo, hi, piece))

            for b, n, lo, hi, piece in pending:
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
        elif batch_size > 1 and not isinstance(problem, DataParallelProblem):
            devices = resolve_devices(problem.device, self.window.devices, self.window.multi_gpu)
            if len(devices) > 1:
                problem = DataParallelProblem(
                    problem,
                    devices=devices,
                    model_batch_size=self.window.model_batch_size,
                    multi_gpu=self.window.multi_gpu,
                )
        solver = self.solver_cls(problem, config=self.solver_config, data=self.data,
                                 output=self.output, **self.solver_kwargs)
        return solver.solve(guidance_masked, mask, batch_size=batch_size, mu_x=mu_x,
                            background=background, generator=generator)