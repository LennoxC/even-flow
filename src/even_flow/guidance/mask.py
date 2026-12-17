"""
Observation masks for guided sampling.

Ground-truth masks (subsample a full field):   GridMask, RandomMask, UnionMask
Station observations (physical values given):  ManualMask

Everything returns a `MaskResult`, which can be unpacked into the legacy
5-tuple or passed straight to GaussNewtonSampler.inference(**result.inference_kwargs()).

Example
-------
    mask = GridMask(keep=10) | RandomMask(n_points=50, seed=0)
    res = mask.apply(guidance)                       # guidance: (C_all, H, W)
    out = sampler.inference(**res.inference_kwargs(), num_steps=15)
    print(res.n_obs)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union
from even_flow.guidance.operator import ObservationOperator

import numpy as np
import torch

# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class MaskResult:
    guidance: np.ndarray            # (..., Cg, *S)
    guidance_masked: np.ndarray     # (..., C_all, *S)  NaN where unobserved
    mask: np.ndarray                # (..., Cg, *S)     float32 {0,1}
    guidance_temporal: np.ndarray   # (..., C_all, *S)
    mask_temporal: np.ndarray       # (..., C_all, *S)
    n_guidance_channels: int = 3
    spatial_ndim: int = 2           # 2 -> S=(H,W), 3 -> S=(T,H,W). Leading batch axis optional.

    @property
    def is_batched(self) -> bool:
        return self.mask.ndim == self.spatial_ndim + 2

    @property
    def n_obs(self) -> int:
        return int(self.mask.sum())

    @property
    def batch_size(self) -> int:
        return self.mask.shape[0] if self.is_batched else 1

    @property
    def n_obs_per_element(self) -> List[int]:
        m = self.mask if self.is_batched else self.mask[None]
        return [int(x) for x in m.reshape(m.shape[0], -1).sum(1)]

    @property
    def n_frames(self) -> Optional[int]:
        return self.mask.shape[-3] if self.spatial_ndim == 3 else None

    @classmethod
    def stack(cls, results: Sequence["MaskResult"]) -> "MaskResult":
        if len({r.n_guidance_channels for r in results}) != 1:
            raise ValueError("All results must use the same n_guidance_channels")
        if len({r.spatial_ndim for r in results}) != 1:
            raise ValueError("Cannot stack 2D and 3D results")
        nd = results[0].spatial_ndim
        if len({r.guidance_masked.shape[-(nd + 1):] for r in results}) != 1:
            raise ValueError(
                "Results differ in (channels, *spatial): "
                + str([r.guidance_masked.shape[-(nd + 1):] for r in results])
                + ". Slice the guidance to the same channel count before masking, "
                  "or build ManualMask with matching n_channels/shape.")

        def cat(name):
            return np.concatenate(
                [getattr(r, name) if r.is_batched else getattr(r, name)[None] for r in results], axis=0)

        return cls(guidance=cat("guidance"), guidance_masked=cat("guidance_masked"), mask=cat("mask"),
                   guidance_temporal=cat("guidance_temporal"), mask_temporal=cat("mask_temporal"),
                   n_guidance_channels=results[0].n_guidance_channels, spatial_ndim=nd)

    @classmethod
    def from_boolean_mask(cls, guidance, mask, n_guidance_channels: int = 3,
                          spatial_ndim: int = 2) -> "MaskResult":
        """guidance and mask share shape (..., C_all, *S) with len(S) == spatial_ndim."""
        guidance = np.asarray(guidance, dtype=np.float32)
        mask = np.asarray(mask, dtype=bool)
        if guidance.shape != mask.shape:
            raise ValueError(f"guidance {guidance.shape} and mask {mask.shape} must match")
        if guidance.ndim not in (spatial_ndim + 1, spatial_ndim + 2):
            raise ValueError(f"Expected (B,)C,{spatial_ndim} spatial dims; got shape {guidance.shape}")
        n = n_guidance_channels
        ch = (Ellipsis, slice(0, n)) + (slice(None),) * spatial_ndim   # channel-axis slice, any rank
        mask_f = mask.astype(np.float32)
        guidance_masked = np.where(mask, guidance, np.nan).astype(np.float32)
        return cls(guidance=guidance[ch], guidance_masked=guidance_masked, mask=mask_f[ch],
                   guidance_temporal=guidance.copy(), mask_temporal=mask_f.copy(),
                   n_guidance_channels=n, spatial_ndim=spatial_ndim)

    @classmethod
    def concat_time(cls, results: Sequence["MaskResult"]) -> "MaskResult":
        """Join consecutive (B,)C,T,H,W chunks, given in time order, into one long trajectory."""
        if any(r.spatial_ndim != 3 for r in results):
            raise ValueError("concat_time needs (T, H, W) results")
        if len({(r.is_batched, r.n_guidance_channels) for r in results}) != 1:
            raise ValueError("Results must agree on batching and n_guidance_channels")

        def cat(name):
            return np.concatenate([getattr(r, name) for r in results], axis=-3)

        return cls(guidance=cat("guidance"), guidance_masked=cat("guidance_masked"), mask=cat("mask"),
                    guidance_temporal=cat("guidance_temporal"), mask_temporal=cat("mask_temporal"),
                    n_guidance_channels=results[0].n_guidance_channels, spatial_ndim=3)

    def inference_kwargs(self, device=None):
        g, m = self.guidance_masked, self.mask
        if not self.is_batched:
            g, m = g[None], m[None]
        if device is not None:
            g = torch.as_tensor(g, dtype=torch.float32, device=device)
            m = torch.as_tensor(m, dtype=torch.float32, device=device)
        return {"guidance_masked": g, "mask": m}

    def as_legacy_tuple(self):
        """(guidance, guidance_masked, mask, guidance_temporal, mask_temporal)."""
        return (self.guidance, self.guidance_masked, self.mask,
                self.guidance_temporal, self.mask_temporal)

    def per_observation(self, values) -> np.ndarray:
        """One value per mask channel -> one per scalar observation, in the order the samplers use.
        E.g. sigma_obs=res.per_observation([0.5, 1.0]) for mixed-unit observation channels."""
        m = self.mask if self.is_batched else self.mask[None]
        v = np.asarray(values, dtype=np.float32)
        if v.shape != (m.shape[1],):
            raise ValueError(f"Expected {m.shape[1]} values (one per mask channel), got {v.shape}")
        full = np.broadcast_to(v.reshape(1, -1, *([1] * self.spatial_ndim)), m.shape)
        return full[m > 0.5]


# --------------------------------------------------------------------------- #
# Ground-truth masks
# --------------------------------------------------------------------------- #
class Mask(ABC):
    """Selects observed locations from a full (C, H, W) field.

    channels: restrict observations to these channel indices (None = all).
    seed:     makes stochastic masks reproducible (None = fresh randomness each call).
    """

    def __init__(self, channels: Optional[Sequence[int]] = None, seed: Optional[int] = None):
        self.channels = None if channels is None else tuple(channels)
        self.seed = seed

    @abstractmethod
    def _sample(self, shape: Tuple[int, int, int], rng: np.random.Generator) -> np.ndarray:
        """Return a boolean (C, H, W) array over all channels."""

    def generate(self, shape, rng=None):
        if len(shape) not in (3, 4):
            raise ValueError(f"Expected (C, H, W) or (C, T, H, W), got {shape}")
        if rng is None:
            rng = np.random.default_rng(self.seed)
        m = self._sample(tuple(shape), rng)
        if self.channels is not None:
            keep = np.zeros(shape[0], dtype=bool)
            keep[list(self.channels)] = True
            m = m & keep.reshape(-1, *([1] * (len(shape) - 1)))
        return m

    def apply(self, guidance, n_guidance_channels=3, rng=None) -> MaskResult:
        """Unbatched: (C,H,W) -> 2D, (C,T,H,W) -> 3D. (A (B,C,H,W) array would be read as 3D; use apply_batch.)"""
        guidance = np.asarray(guidance)
        if guidance.ndim not in (3, 4):
            raise ValueError(f"guidance must be (C,H,W) or (C,T,H,W), got {guidance.shape}")
        m = self.generate(guidance.shape, rng)
        res = MaskResult.from_boolean_mask(guidance, m, n_guidance_channels, spatial_ndim=guidance.ndim - 1)
        if res.n_obs == 0:
            raise ValueError("Mask selected no observations in the guidance channels.")
        return res

    def apply_batch(self, guidance, batch_size=None, n_guidance_channels=3, rng=None,
                    spatial_ndim: int = 2) -> MaskResult:
        """spatial_ndim is required to disambiguate rank-4 input: (B,C,H,W) vs (C,T,H,W)."""
        guidance = np.asarray(guidance)
        sample_ndim = spatial_ndim + 1
        if guidance.ndim == sample_ndim:
            if batch_size is None:
                raise ValueError("batch_size is required for unbatched guidance")
            guidance = np.broadcast_to(guidance, (batch_size, *guidance.shape))
        elif guidance.ndim != sample_ndim + 1 or (batch_size is not None and batch_size != guidance.shape[0]):
            raise ValueError(f"guidance {guidance.shape} incompatible with spatial_ndim={spatial_ndim}, batch_size={batch_size}")
        if rng is None:
            rng = np.random.default_rng(self.seed)
        return MaskResult.stack([self.apply(g, n_guidance_channels, rng) for g in guidance])

    __call__ = apply

    def __or__(self, other: "Mask") -> "UnionMask":
        return UnionMask(self, other)


class GridMask(Mask):
    """Every `keep`-th pixel. keep/offset: int or one entry per spatial axis.
    2D: (y, x). 3D: (t, y, x). An int applies to the *spatial* axes only, so in 3D every frame
    is observed; pass e.g. keep=(4, 10, 10) to also subsample in time."""

    def __init__(self, keep, offset=0, **kw):
        super().__init__(**kw)
        self.keep, self.offset = keep, offset

    @staticmethod
    def _expand(v, nd, fill):
        if isinstance(v, int):
            return (fill,) * (nd - 2) + (v, v)      # time axis (if any) gets `fill`
        v = tuple(v)
        if len(v) != nd:
            raise ValueError(f"Expected {nd} entries (one per spatial axis), got {v}")
        return v

    def _sample(self, shape, rng):
        nd = len(shape) - 1
        step, off = self._expand(self.keep, nd, 1), self._expand(self.offset, nd, 0)
        if min(step) < 1:
            raise ValueError("keep must be >= 1")
        m = np.zeros(shape, dtype=bool)
        m[(slice(None),) + tuple(slice(o, None, s) for o, s in zip(off, step))] = True
        return m


class RandomMask(Mask):
    """n_points (per channel) or fraction of the pixels.

    shared_across_channels: same locations for all channels.
    shared_across_time (3D only): draw (y,x) locations once and observe them at every frame,
        i.e. stations. n_points / fraction then refer to the H*W grid, so n_obs = n_points*T per channel.
        If False, points are drawn uniformly over T*H*W (independent space-time samples)."""

    def __init__(self, n_points=None, fraction=None, shared_across_channels=False,
                 shared_across_time=False, **kw):
        super().__init__(**kw)
        if (n_points is None) == (fraction is None):
            raise ValueError("Specify exactly one of n_points or fraction")
        self.n_points, self.fraction = n_points, fraction
        self.shared, self.shared_time = shared_across_channels, shared_across_time

    def _sample(self, shape, rng):
        C, *spatial = shape
        if self.shared_time and len(spatial) != 3:
            raise ValueError("shared_across_time requires (C, T, H, W) data")
        draw_shape = tuple(spatial[1:]) if self.shared_time else tuple(spatial)
        N = int(np.prod(draw_shape))
        n = self.n_points if self.n_points is not None else int(round(self.fraction * N))
        if not 1 <= n <= N:
            raise ValueError(f"Cannot draw {n} points from {N} pixels")

        def draw():
            flat = np.zeros(N, dtype=bool)
            flat[rng.choice(N, size=n, replace=False)] = True
            f = flat.reshape(draw_shape)
            return np.broadcast_to(f, spatial) if self.shared_time else f   # (T,H,W) via broadcast

        if self.shared:
            return np.broadcast_to(draw(), shape).copy()
        return np.stack([draw() for _ in range(C)])


class UnionMask(Mask):
    """Observed wherever any sub-mask observes. Build with `a | b`."""

    def __init__(self, *masks: Mask, **kw):
        super().__init__(**kw)
        self.masks = masks

    def _sample(self, shape, rng):
        out = np.zeros(shape, dtype=bool)
        for m in self.masks:
            out |= m.generate(shape, rng)
        return out


# --------------------------------------------------------------------------- #
# Station observations
# --------------------------------------------------------------------------- #
@dataclass
class Observation:
    """One station. pos=(x, y). values: one per channel, None = unobserved.
    3D only: `t` = frame index, list of indices, or None (= all frames). Each channel value may be
    a scalar (broadcast to all selected frames) or a 1D array aligned with `t`; NaN entries = missing."""
    pos: Tuple[int, int]
    values: Sequence = field(default_factory=list)
    t: Union[None, int, Sequence[int]] = None

    @classmethod
    def from_tuple(cls, ob) -> "Observation":
        """Legacy form: (pos, temp_C, u, v[, mag])."""
        pos, *values = ob
        return cls(tuple(pos), list(values))


class ManualMask:
    """Builds guidance from explicit station observations.

    observations: one entry per batch element; each is an Observation / legacy tuple,
                  or a list of them for several stations in the same batch element.
    norm_params:  {channel_name: {"mean":..., "std":...}} used to normalise the values.
                  None = values are already normalised.
    channel_names: names aligned with channel index (only used with norm_params).
    temperature_in_celsius: channel 0 is given in Celsius and converted to Kelvin before normalising.
    """

    def __init__(self, observations: Sequence,
                 channel_names: Optional[Sequence[str]] = None,
                 norm_params: Optional[Dict[str, Dict[str, float]]] = None,
                 shape: Tuple[int, ...] = (1024, 1024),
                 n_channels: Optional[int] = None,
                 temperature_in_celsius: Optional[bool] = None,
                 operator: Optional[ObservationOperator] = None):
        """With `operator`, the mask lives in the operator's output space: channel_names / n_channels
        default to the operator's, values are given in the operator's output units, and the
        Celsius->Kelvin conversion is off. Without it: n_channels=3, temperature_in_celsius=True."""
        if channel_names is None and operator is not None:
            channel_names = operator.channel_names
        if channel_names is None:
            raise ValueError("channel_names is required (or pass an operator that defines channel_names)")
        if n_channels is None:
            n_channels = len(channel_names) if operator is not None else 3
        if temperature_in_celsius is None:
            temperature_in_celsius = operator is None
        self.operator = operator
        self.observations: List[List[Observation]] = [self._as_station_list(o) for o in observations]
        self.norm_params, self.channel_names = norm_params, tuple(channel_names)
        self.shape, self.n_channels, self.celsius = tuple(shape), n_channels, temperature_in_celsius
        if norm_params is not None:
            missing = [c for c in self.channel_names[:n_channels] if c not in norm_params]
            if missing:
                raise KeyError(f"norm_params missing channels: {missing}")

    @staticmethod
    def _as_station_list(o) -> List[Observation]:
        items = o if isinstance(o, list) else [o]
        return [x if isinstance(x, Observation) else Observation.from_tuple(x) for x in items]

    def build(self) -> MaskResult:
        nd = len(self.shape)
        if nd not in (2, 3):
            raise ValueError("shape must be (H, W) or (T, H, W)")
        H, W = self.shape[-2:]
        B = len(self.observations)
        mask = np.zeros((B, self.n_channels, *self.shape), dtype=bool)
        guidance = np.zeros(mask.shape, dtype=np.float32)

        for b, stations in enumerate(self.observations):
            for ob in stations:
                x, y = ob.pos
                if not (0 <= x < W and 0 <= y < H):
                    raise ValueError(f"Position {ob.pos} outside grid {(W, H)} (pos is (x, y))")
                if nd == 3:
                    T = self.shape[0]
                    ts = np.arange(T) if ob.t is None else np.atleast_1d(np.asarray(ob.t, dtype=int))
                    if ts.min() < 0 or ts.max() >= T:
                        raise ValueError(f"Frame index out of range [0, {T}) for station {ob.pos}")
                elif ob.t is not None:
                    raise ValueError("Observation.t given but ManualMask shape is 2D")

                vals = (list(ob.values) + [None] * self.n_channels)[: self.n_channels]
                for c, v in enumerate(vals):
                    if v is None:
                        continue
                    v = np.asarray(v, dtype=np.float64)
                    if c == 0 and self.celsius:
                        v = v + 273.15
                    if self.norm_params is not None:
                        p = self.norm_params[self.channel_names[c]]
                        v = (v - p["mean"]) / p["std"]
                    if nd == 2:
                        if v.ndim != 0:
                            raise ValueError("2D observations take scalar values")
                        guidance[b, c, y, x] = v
                        mask[b, c, y, x] = True
                    else:
                        v = np.broadcast_to(v, ts.shape)       # scalar or len(ts) series
                        ok = ~np.isnan(v)                      # NaN = missing at that frame
                        guidance[b, c, ts[ok], y, x] = v[ok]
                        mask[b, c, ts[ok], y, x] = True

        res = MaskResult.from_boolean_mask(guidance, mask, self.n_channels, spatial_ndim=nd)
        if res.n_obs == 0:
            raise ValueError("No observations were provided.")
        return res


def build_mask(guidance, keep):
    return GridMask(keep).apply(guidance).as_legacy_tuple()

def build_random_mask(guidance, keep):
    return RandomMask(n_points=keep).apply(guidance).as_legacy_tuple()