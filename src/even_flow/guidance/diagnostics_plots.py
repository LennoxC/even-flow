"""
Plotting helpers for GaussNewtonSampler diagnostics (records from DiagnosticsStore, or plain dicts).

Channel names: call `set_channel_names(problem)` once (uses problem.var_idx_map), or pass
`channel_names=` to any function as the problem, an {idx: name} dict, or a list. All maps use
origin="lower", so y=0 is the bottom row; terrain must be indexed [y, x] the same way.

Per-record (one `store[i]`):
    plot_influence(item, terrain)           footprint of each diagnosed observation: channels x time
    plot_update(item, terrain)              decoded update dx (post-GN minus pre-GN): channels x time (+ mean over t)
    plot_observation_map(item, terrain)     observation locations on terrain, with a text summary
    plot_record(item, terrain)              all three of the above, returned as a dict of figures
    summarize(item)                         the summary as a string
    plot_assimilation(item)                 before / after vs the observed value (needs obs_target/before/after)

Across records (the whole store):
    plot_convergence(store)                 residual norms, update RMS, gradient norms over iterations
    plot_assimilation(store)                RMSE before/after and "fraction of gap closed" over iterations

Large arrays are block-averaged to <= `max_px` on the long side before drawing, and only the slice
being drawn is read from the memory map. Observation positions are in the *unpooled* grid; pass
`pool=` (or a `terrain` at full resolution) when you used diag_pool > 1.
"""
from __future__ import annotations

import warnings
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize

__all__ = ["plot_influence", "plot_update", "plot_observation_map", "plot_record", "summarize",
           "plot_convergence", "plot_assimilation", "set_channel_names"]

_ASSIM_KEYS = ("obs_target", "obs_before", "obs_after")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
_DEFAULT_CHANNEL_NAMES = None


def _resolve_names(spec):
    """None | sequence of names | {idx: name} | object with .var_idx_map  ->  list ordered by channel index."""
    if spec is None:
        return None
    m = getattr(spec, "var_idx_map", spec if isinstance(spec, dict) else None)
    if m is not None:
        out = [f"ch{i}" for i in range(max(int(k) for k in m) + 1)]
        for idx, name in m.items():
            out[int(idx)] = str(name)
        return out
    return list(spec)


def set_channel_names(spec):
    """Set the default channel names for every plot, e.g. set_channel_names(problem).
    Accepts the problem (uses problem.var_idx_map), an {idx: name} dict, or a list of names."""
    global _DEFAULT_CHANNEL_NAMES
    _DEFAULT_CHANNEL_NAMES = _resolve_names(spec)


def _labels(n, labels, prefix):
    if prefix == "ch":      # channel labels: explicit argument > set_channel_names default > "ch{i}"
        labels = _resolve_names(labels) if labels is not None else _DEFAULT_CHANNEL_NAMES
    out = [] if labels is None else list(labels)[:n]
    return out + [f"{prefix}{i}" for i in range(len(out), n)]


def _parse_pos(pos):
    """(b, c, t, y, x) for 3D data, (b, c, y, x) for 2D (t is None)."""
    p = [int(v) for v in pos]
    if len(p) == 5:
        return tuple(p)
    if len(p) == 4:
        return p[0], p[1], None, p[2], p[3]
    raise ValueError(f"Unexpected obs_pos {pos}")


def _block_mean(a, f):
    if f <= 1:
        return a
    H, W = a.shape[-2:]
    H2, W2 = H // f * f, W // f * f
    a = a[..., :H2, :W2]
    return a.reshape(*a.shape[:-2], H2 // f, f, W2 // f, f).mean(axis=(-3, -1))


def _fit_terrain(terrain, Hp, Wp, pool):
    """Centre-crop / edge-pad terrain to the (pooled) data grid, then pool it."""
    t = np.asarray(terrain, np.float32)
    Ht, Wt = Hp * pool, Wp * pool
    dh, dw = max(t.shape[0] - Ht, 0), max(t.shape[1] - Wt, 0)
    t = t[dh // 2: dh // 2 + min(Ht, t.shape[0]), dw // 2: dw // 2 + min(Wt, t.shape[1])]
    if t.shape[0] < Ht - pool or t.shape[1] < Wt - pool:
        warnings.warn(f"terrain {np.shape(terrain)} is smaller than the data grid {(Ht, Wt)}; edge-padded")
    t = np.pad(t, ((0, Ht - t.shape[0]), (0, Wt - t.shape[1])), mode="edge")
    return _block_mean(t, pool)


class _Grid:
    """Maps the full-resolution observation coordinates onto the downsampled plotting grid."""

    def __init__(self, item, terrain, pool, max_px):
        Hp, Wp = item["dx_decoded"].shape[-2:]
        if pool is None:
            pool = max(1, int(round(np.shape(terrain)[0] / Hp))) if terrain is not None else 1
        self.Hp, self.Wp, self.pool = Hp, Wp, pool
        self.f = max(1, int(np.ceil(max(Hp, Wp) / max_px)))
        self.terrain = None
        if terrain is not None:
            self.terrain = _block_mean(_fit_terrain(terrain, Hp, Wp, pool), self.f)

    @property
    def shape(self):
        return self.Hp // self.f, self.Wp // self.f

    def down(self, a):
        return _block_mean(np.asarray(a, np.float32), self.f)

    def xy(self, x, y):
        s = self.pool * self.f
        return (x + 0.5) / s - 0.5, (y + 0.5) / s - 0.5


def _contour(ax, grid, color="w"):
    if grid.terrain is not None and np.ptp(grid.terrain) > 0:
        ax.contour(grid.terrain, levels=6, colors=color, linewidths=0.3, alpha=0.5)


def _flat(ax, vmax):
    ax.set_facecolor("0.93")
    ax.text(0.5, 0.5, f"≈ 0\n(max {vmax:.1e})", transform=ax.transAxes, ha="center", va="center",
            fontsize=8, color="0.4")


def _bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def _finish(fig, save):
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def _records(source):
    return [source] if isinstance(source, dict) else [source[i] for i in range(len(source))]


def _record_ticks(ax, recs, max_ticks=16):
    sel = np.arange(len(recs))[::max(1, int(np.ceil(len(recs) / max_ticks)))]
    ax.set_xticks(sel)
    ax.set_xticklabels([f"{tuple(recs[i]['iteration'])}\ns={recs[i]['s']:.2f}" for i in sel], fontsize=7)


def _has_assim(item):
    return all(k in item for k in _ASSIM_KEYS)


def _assim_arrays(item):
    tgt, bef, aft = (np.asarray(item[k], np.float64) for k in _ASSIM_KEYS)
    ch = (np.asarray(item["obs_all_pos"])[:, 1].astype(int) if "obs_all_pos" in item
          else np.zeros(tgt.shape, int))
    return tgt, bef, aft, ch


def _closure(tgt, bef, aft, min_gap):
    """Fraction of the (target - before) gap closed by the update; 1 = fitted exactly."""
    gap = tgt - bef
    ok = np.abs(gap) > min_gap
    return (aft[ok] - bef[ok]) / gap[ok]


# --------------------------------------------------------------------------- #
# summary text
# --------------------------------------------------------------------------- #
def summarize(item, channel_names=None, pool=1, min_gap=0.02) -> str:
    C = len(item["dx_decoded_rms"])
    cn = _labels(C, channel_names, "ch")
    rb, ra = float(item["resid_norm_before"]), float(item["resid_norm_after"])
    pct = f"({100 * (ra - rb) / rb:+.1f}%)" if rb > 0 else ""
    L = [f"iteration {tuple(item['iteration'])}   step {item['step']}",
         f"s = {item['s']:.3f}   space = {item['space']}",
         f"|r| (obs space, all obs)",
         f"   {rb:.4g} -> {ra:.4g} {pct}", ""]

    L.append("|dy/dz| (latent grad norm)")
    for j, g in zip(item["obs_index"], np.asarray(item["obs_grad_norm"], float)):
        L.append(f"   obs {j}: {g:.3g}")

    L += ["", "decoded dx rms"]
    L += [f"   {cn[c]}: {float(v):.3g}" for c, v in enumerate(np.asarray(item["dx_decoded_rms"], float))]
    lat = np.asarray(item["dx_latent_rms"], float)
    L += ["", f"latent dx rms: mean {lat.mean():.3g}, max {lat.max():.3g}"]

    L += ["", "dx at obs pixel (own channel)"]
    for j, pos in zip(item["obs_index"], item["obs_pos"]):
        b, c, t, y, x = _parse_pos(pos)
        idx = (b, c, y // pool, x // pool) if t is None else (b, c, t, y // pool, x // pool)
        try:
            L.append(f"   obs {j}: {float(item['dx_decoded'][idx]):+.3g}")
        except IndexError:
            L.append(f"   obs {j}: n/a (check pool=)")

    if _has_assim(item):
        tgt, bef, aft, _ = _assim_arrays(item)
        cl = _closure(tgt, bef, aft, min_gap)
        L += ["", f"all {tgt.size} obs (normalised units)",
              f"   RMSE {np.sqrt(np.mean((tgt - bef) ** 2)):.3g} -> {np.sqrt(np.mean((tgt - aft) ** 2)):.3g}"]
        if cl.size:
            L.append(f"   median gap closed {np.median(cl):.2f}")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# per-record plots
# --------------------------------------------------------------------------- #
def plot_influence(item, terrain=None, channel_names=None, time_labels=None, *, obs=None, pool=None,
                   max_px=360, cmap="magma", log=False, robust=99.5, zero_tol=1e-5, save=None):
    """
    For each diagnosed observation: |change in decoded field per unit change of that observation|,
    as a channels x time grid. Colour scale is shared across time within a channel. Star = the
    observation; red frame = the panel (channel, time) it was taken in. Rows whose maximum is below
    `zero_tol` are drawn blank (they are float noise, not signal).
    obs: which diagnosed observations to draw (indices into item['obs_index']); default all.
    log: log colour scale (3 decades below the max), useful for the long tails.
    """
    fps = item["obs_footprint"]
    C = fps.shape[1]
    T = 1 if fps.ndim == 4 else fps.shape[2]
    cn, tl = _labels(C, channel_names, "ch"), _labels(T, time_labels, "t")
    sel = list(range(fps.shape[0])) if obs is None else list(obs)
    grid = _Grid(item, terrain, pool, max_px)

    fig = plt.figure(figsize=(2.7 * T + 1.8, (2.3 * C + 0.9) * len(sel)), layout="constrained")
    fig.suptitle(f"Observation influence | iteration {tuple(item['iteration'])}, step {item['step']}, "
                 f"s={item['s']:.3f}, {item['space']} units", fontsize=12)
    subs = fig.subfigures(len(sel), 1, squeeze=False).ravel()

    for sf, i in zip(subs, sel):
        j = item["obs_index"][i]
        b, c0, t0, y0, x0 = _parse_pos(item["obs_pos"][i])
        fp = fps[i]
        fp = fp if fp.ndim == 4 else fp[:, None]
        px, py = grid.xy(x0, y0)
        where = f"{cn[c0]}" + ("" if t0 is None else f", {tl[t0]}") + f", y={y0}, x={x0}"
        sf.suptitle(f"obs {j} ({where})   |dy/dz| = {float(item['obs_grad_norm'][i]):.3g}", fontsize=10)
        axs = sf.subplots(C, T, squeeze=False)

        for c in range(C):
            ds = grid.down(np.abs(fp[c]))                      # (T, H, W): reads this channel only
            vmax = float(np.nanpercentile(ds, robust))
            live = vmax >= zero_tol
            norm = LogNorm(vmin=vmax * 1e-3, vmax=vmax) if (live and log) else Normalize(0, vmax)
            for t in range(T):
                ax = axs[c, t]
                _bare(ax)
                if live:
                    im = ax.imshow(np.clip(ds[t], vmax * 1e-3, None) if log else ds[t], norm=norm, cmap=cmap,
                                   origin="lower")
                    ax.set_autoscale_on(False)
                    _contour(ax, grid)
                    ax.plot(px, py, "*", ms=9, mfc="w", mec="k", mew=0.8)
                else:
                    _flat(ax, vmax)
                if c == c0 and (t0 is None or t == t0):
                    for sp in ax.spines.values():
                        sp.set_edgecolor("tab:red")
                        sp.set_linewidth(2.5)
                if c == 0:
                    ax.set_title(tl[t], fontsize=10)
            axs[c, 0].set_ylabel(f"{cn[c]}\nmax {vmax:.2g}", fontsize=9)
            if live:
                sf.colorbar(im, ax=list(axs[c]), shrink=0.9, pad=0.01, aspect=20)
    return _finish(fig, save)


def plot_update(item, terrain=None, channel_names=None, time_labels=None, *, member=0, pool=None,
                max_px=360, cmap="RdBu_r", robust=99.5, zero_tol=1e-5, save=None):
    """
    Decoded update dx = (field after the Gauss-Newton step) - (field before), channels x time, plus a
    mean-over-time column. Symmetric colour scale per channel. Circles = diagnosed observations of
    this batch member (drawn on their own time panel and on the mean column).
    """
    dx = item["dx_decoded"][member]
    dx = dx if dx.ndim == 4 else dx[:, None]
    C, T = dx.shape[:2]
    ncols = T + int(T > 1)
    cn, tl = _labels(C, channel_names, "ch"), _labels(T, time_labels, "t")
    grid = _Grid(item, terrain, pool, max_px)
    rms = np.asarray(item["dx_decoded_rms"], float)
    marks = [(item["obs_index"][i], *_parse_pos(p)) for i, p in enumerate(item["obs_pos"])]

    fig, axs = plt.subplots(C, ncols, figsize=(2.7 * ncols + 1.8, 2.3 * C + 1.0), squeeze=False,
                            layout="constrained")
    fig.suptitle(f"Decoded update dx | iteration {tuple(item['iteration'])}, step {item['step']}, "
                 f"s={item['s']:.3f}, {item['space']} units, member {member}", fontsize=12)

    for c in range(C):
        ds = grid.down(dx[c])                                   # (T, H, W)
        panels = np.concatenate([ds, ds.mean(0, keepdims=True)]) if T > 1 else ds
        vmax = float(np.nanpercentile(np.abs(panels), robust))
        live = vmax >= zero_tol
        for tt in range(ncols):
            ax = axs[c, tt]
            _bare(ax)
            if live:
                im = ax.imshow(panels[tt], cmap=cmap, vmin=-vmax, vmax=vmax, origin="lower")
                ax.set_autoscale_on(False)
                _contour(ax, grid, color="k")
                for j, b, c0, t0, y0, x0 in marks:
                    if b == member and (t0 is None or tt == T or tt == t0):
                        px, py = grid.xy(x0, y0)
                        ax.plot(px, py, "o", ms=5, mfc="none", mec="k", mew=1.1)
                        ax.annotate(str(j), (px, py), xytext=(4, 4), textcoords="offset points", fontsize=7)
            else:
                _flat(ax, vmax)
            if c == 0:
                ax.set_title(tl[tt] if tt < T else "mean over t", fontsize=10)
        axs[c, 0].set_ylabel(f"{cn[c]}\nrms {rms[c]:.2g}\nmax|dx| {vmax:.2g}", fontsize=9)
        if live:
            fig.colorbar(im, ax=list(axs[c]), shrink=0.9, pad=0.01, aspect=20)
    return _finish(fig, save)


def plot_observation_map(item, terrain=None, channel_names=None, *, member=0, pool=None, max_px=900,
                         show_summary=True, save=None):
    """
    Observation locations on the terrain. Big stars = diagnosed observations; small dots = every
    observation, coloured by channel (only if the record has `obs_all_pos`). Summary text on the right.
    """
    grid = _Grid(item, terrain, pool, max_px)
    C = len(item["dx_decoded_rms"])
    cn = _labels(C, channel_names, "ch")
    if show_summary:
        fig, (ax, axt) = plt.subplots(1, 2, figsize=(15, 8), gridspec_kw={"width_ratios": [3, 1.3]},
                                      layout="constrained")
    else:
        fig, ax = plt.subplots(figsize=(11, 8), layout="constrained")

    h, w = grid.shape
    if grid.terrain is not None:
        im = ax.imshow(grid.terrain, cmap="gist_earth", origin="lower")
        fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01, label="terrain")
    else:
        ax.set_facecolor("0.92")
        ax.set_xlim(-0.5, w - 0.5)
        ax.set_ylim(-0.5, h - 0.5)
        ax.set_aspect("equal")
    ax.set_autoscale_on(False)

    if "obs_all_pos" in item:
        P = np.asarray(item["obs_all_pos"]).astype(int)
        P = P[P[:, 0] == member]
        for c in np.unique(P[:, 1]):
            Q = P[P[:, 1] == c]
            xs, ys = grid.xy(Q[:, -1], Q[:, -2])
            ax.scatter(xs, ys, s=14, color=plt.get_cmap("tab10")(int(c) % 10), edgecolors="k",
                       linewidths=0.3, alpha=0.8, label=f"{cn[c] if c < C else c} ({len(Q)})")
        ax.legend(title="all obs", loc="lower left", fontsize=8)
    for j, pos in zip(item["obs_index"], item["obs_pos"]):
        b, c, t, y, x = _parse_pos(pos)
        if b != member:
            continue
        px, py = grid.xy(x, y)
        ax.plot(px, py, "*", ms=18, mfc="yellow", mec="k", mew=1.2)
        ax.annotate(f"#{j}", (px, py), xytext=(8, 8), textcoords="offset points", fontsize=10,
                    fontweight="bold", color="k", bbox=dict(boxstyle="round,pad=0.15", fc="w", alpha=0.8))
    ax.set_title("Observation locations", fontsize=12)
    _bare(ax)

    if show_summary:
        axt.axis("off")
        axt.text(0.0, 1.0, summarize(item, channel_names, pool=grid.pool), va="top", ha="left",
                 family="monospace", fontsize=9, transform=axt.transAxes)
    return _finish(fig, save)


def plot_record(item, terrain=None, channel_names=None, time_labels=None, *, pool=None, member=0):
    """Influence + update + map for one record. Returns {'influence', 'update', 'map'} figures."""
    return {
        "influence": plot_influence(item, terrain, channel_names, time_labels, pool=pool),
        "update": plot_update(item, terrain, channel_names, time_labels, member=member, pool=pool),
        "map": plot_observation_map(item, terrain, channel_names, member=member, pool=pool),
    }


# --------------------------------------------------------------------------- #
# across iterations
# --------------------------------------------------------------------------- #
def plot_convergence(source, channel_names=None, save=None):
    """
    source: DiagnosticsStore, or a list of records. Only small arrays are read (no big-field I/O).
    Panels: residual norm before/after, decoded dx RMS per channel, latent dx RMS (mean, min-max band),
    latent gradient norm of each diagnosed observation. Each iteration is one x position.
    """
    recs = _records(source)
    x = np.arange(len(recs))
    rb = np.array([r["resid_norm_before"] for r in recs], float)
    ra = np.array([r["resid_norm_after"] for r in recs], float)
    rms = np.stack([np.asarray(r["dx_decoded_rms"], float) for r in recs])
    lat = np.stack([np.asarray(r["dx_latent_rms"], float) for r in recs])
    gn = np.stack([np.asarray(r["obs_grad_norm"], float) for r in recs])
    cn = _labels(rms.shape[1], channel_names, "ch")
    tiny = 1e-12

    fig, axs = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    ax = axs[0, 0]
    ax.plot(x, rb, "o-", label="before"); ax.plot(x, ra, "s-", label="after")
    ax.set_yscale("log"); ax.set_title("|r| over all observations"); ax.legend()

    ax = axs[0, 1]
    for c in range(rms.shape[1]):
        ax.plot(x, np.maximum(rms[:, c], tiny), "o-", label=cn[c])
    ax.set_yscale("log"); ax.set_title("decoded dx RMS per channel"); ax.legend(fontsize=8)

    ax = axs[1, 0]
    ax.plot(x, lat.mean(1), "o-", label="mean"); ax.fill_between(x, lat.min(1), lat.max(1), alpha=0.25, label="min-max")
    ax.set_title("latent dx RMS (over latent channels)"); ax.legend()

    ax = axs[1, 1]
    for k, j in enumerate(recs[0]["obs_index"]):
        ax.plot(x, np.maximum(gn[:, k], tiny), "o-", label=f"obs {j}")
    ax.set_yscale("log"); ax.set_title("|dy/dz| latent gradient norm"); ax.legend(fontsize=8)

    for ax in axs.ravel():
        _record_ticks(ax, recs)
        ax.grid(alpha=0.3)
    return _finish(fig, save)


# --------------------------------------------------------------------------- #
# data-assimilation performance: previous value vs adjusted value vs observed value
# --------------------------------------------------------------------------- #
def plot_assimilation(source, channel_names=None, *, sigma_obs=None, min_gap=0.02, save=None):
    """
    How far one Gauss-Newton update moved the model's value at the observation points towards the
    observed value (all values in observation space, i.e. normalised decoded units).

    source = one record -> scatter (target vs before/after, vertical segments = the shift), residual
             histograms, 'fraction of gap closed' histogram (1 = fitted exactly, 0 = unmoved) and
             per-channel RMSE.
    source = store / list -> RMSE before/after and median gap closed for every iteration.
    Needs obs_target / obs_before / obs_after in the records (see the sampler patch); otherwise falls
    back to plot_convergence. min_gap ignores observations whose initial misfit is below this.
    """
    recs = _records(source)
    if not all(_has_assim(r) for r in recs):
        warnings.warn("records lack obs_target/obs_before/obs_after; showing plot_convergence instead")
        return plot_convergence(recs, channel_names, save)
    return _assim_record(recs[0], channel_names, sigma_obs, min_gap, save) if isinstance(source, dict) \
        else _assim_history(recs, min_gap, save)


def _assim_record(item, channel_names, sigma_obs, min_gap, save):
    tgt, bef, aft, ch = _assim_arrays(item)
    chans = np.unique(ch)
    cn = _labels(int(chans.max()) + 1, channel_names, "ch")
    col = lambda c: plt.get_cmap("tab10")(int(c) % 10)
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), layout="constrained")
    rm = lambda a: float(np.sqrt(np.mean(a ** 2)))
    fig.suptitle(f"Assimilation at iteration {tuple(item['iteration'])} (s={item['s']:.3f}) | "
                 f"RMSE {rm(tgt - bef):.3g} -> {rm(tgt - aft):.3g}  ({tgt.size} obs)", fontsize=12)

    ax = axs[0, 0]
    lo, hi = min(tgt.min(), bef.min(), aft.min()), max(tgt.max(), bef.max(), aft.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.vlines(tgt, bef, aft, color="0.7", lw=0.6)
    ax.scatter(tgt, bef, s=16, facecolors="none", edgecolors="0.45", label="before")
    ax.scatter(tgt, aft, s=16, c=[col(c) for c in ch], edgecolors="k", linewidths=0.3, label="after")
    ax.set_xlabel("observed value"); ax.set_ylabel("model value at obs"); ax.legend(); ax.set_aspect("equal")
    ax.set_title("model value vs observation (1:1 = perfect)")

    ax = axs[0, 1]
    bins = np.linspace(min((tgt - bef).min(), (tgt - aft).min()), max((tgt - bef).max(), (tgt - aft).max()), 40)
    ax.hist(tgt - bef, bins, alpha=0.5, label="before"); ax.hist(tgt - aft, bins, alpha=0.5, label="after")
    ax.axvline(0, color="k", lw=0.8)
    if sigma_obs is not None:
        for s_ in (-sigma_obs, sigma_obs):
            ax.axvline(s_, color="tab:red", ls=":", lw=1)
    ax.set_xlabel("observed - model"); ax.set_title("residuals"); ax.legend()

    ax = axs[1, 0]
    cl = _closure(tgt, bef, aft, min_gap)
    ax.hist(np.clip(cl, -1, 2), np.linspace(-1, 2, 31), color="tab:green", alpha=0.7)
    ax.axvline(0, color="k", lw=0.8); ax.axvline(1, color="k", ls="--", lw=0.8)
    ax.set_xlabel("fraction of initial gap closed (clipped to [-1, 2])")
    ax.set_title(f"gap closed: median {np.median(cl):.2f}  (|gap| > {min_gap})" if cl.size else "no gaps above min_gap")

    ax = axs[1, 1]
    xs = np.arange(len(chans)); wd = 0.38
    rb = [rm((tgt - bef)[ch == c]) for c in chans]; ra = [rm((tgt - aft)[ch == c]) for c in chans]
    ax.bar(xs - wd / 2, rb, wd, label="before", color="0.6"); ax.bar(xs + wd / 2, ra, wd, label="after")
    ax.set_xticks(xs); ax.set_xticklabels([f"{cn[c]}\n(n={int((ch == c).sum())})" for c in chans])
    ax.set_title("RMSE per channel"); ax.legend()
    return _finish(fig, save)


def _assim_history(recs, min_gap, save):
    stats = []
    for r in recs:
        tgt, bef, aft, _ = _assim_arrays(r)
        cl = _closure(tgt, bef, aft, min_gap)
        q = np.percentile(cl, [25, 50, 75]) if cl.size else [np.nan] * 3
        stats.append((np.sqrt(np.mean((tgt - bef) ** 2)), np.sqrt(np.mean((tgt - aft) ** 2)), *q))
    rb, ra, q1, q2, q3 = np.array(stats).T
    x = np.arange(len(recs))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    axs[0].plot(x, rb, "o-", label="before"); axs[0].plot(x, ra, "s-", label="after")
    axs[0].set_yscale("log"); axs[0].set_title("RMSE at observations (obs space)"); axs[0].legend()
    axs[1].plot(x, q2, "o-"); axs[1].fill_between(x, q1, q3, alpha=0.25)
    axs[1].axhline(1, color="k", ls="--", lw=0.8); axs[1].axhline(0, color="k", lw=0.8)
    axs[1].set_title("fraction of gap closed per update (median, IQR)")
    for ax in axs:
        _record_ticks(ax, recs); ax.grid(alpha=0.3)
    return _finish(fig, save)