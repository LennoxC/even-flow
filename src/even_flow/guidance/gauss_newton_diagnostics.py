from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from even_flow.guidance.config import DiagnosticsConfig
from even_flow.guidance.diagnostics_store import DiagnosticsStore
from even_flow.guidance.gauss_newton import GaussNewtonSolver
from even_flow.guidance._common import schedule_steps


class GaussNewtonDiagnosticSolver(GaussNewtonSolver):
    """GaussNewtonSolver that records diagnostics at selected steps.

    out["diagnostics"] is a list of dicts (sink=None) or a DiagnosticsStore.
    """

    def __init__(self, problem, config=None, data=None, output=None,
                 diagnostics: Optional[DiagnosticsConfig] = None):
        super().__init__(problem, config, data, output)
        self.diag = diagnostics or DiagnosticsConfig()
        self._sink, self._own_sink, self._records = None, False, []

    # ---- hooks ----------------------------------------------------------------------
    def _on_start(self, obs):
        d = self.diag
        self._sink, self._own_sink, self._records = None, False, []

        n_run = len(schedule_steps(self.cfg.num_steps, self.cfg.strength))
        for k in d.steps:
            if not -n_run <= k < n_run:
                raise ValueError(f"diagnostic step {k} out of range for {n_run} executed steps")
        self._steps = {k % n_run for k in d.steps}

        self._obs_ids = list(d.obs) if d.obs is not None else np.unique(
            np.linspace(0, obs.n - 1, min(d.max_obs, obs.n)).round().astype(int)).tolist()
        if any(not 0 <= j < obs.n for j in self._obs_ids):
            raise ValueError(f"diagnostic obs must be indices in [0, {obs.n})")
        self._obs_pos = [tuple(int(v) for v in torch.unravel_index(obs.idx[j], obs.mask_shape))
                         for j in self._obs_ids]
        self._all_pos = torch.stack(torch.unravel_index(obs.idx, obs.mask_shape), dim=1).cpu()

        # opened after validation so a bad argument can't leak a writer thread
        if d.sink is not None:
            self._own_sink = isinstance(d.sink, (str, Path))
            self._sink = DiagnosticsStore(d.sink, mode="w") if self._own_sink else d.sink

    def _on_update(self, obs, i, k, step, s, xt, t, dx, r):
        if i not in self._steps:
            return
        rec = self._record(obs, i, k, step, s, xt, t, dx, r)
        if self._sink is not None:
            self._sink.append(rec)
        else:
            self._records.append(rec)

    def _on_finish(self, out):
        if self._sink is None:
            out["diagnostics"] = self._records
            return
        self._sink.flush()                       # re-raises writer errors
        if self._own_sink:
            self._sink.close()
            out["diagnostics"] = DiagnosticsStore(self.diag.sink)     # read-only, lazy
        else:
            out["diagnostics"] = self._sink

    def _on_cleanup(self):
        if self._own_sink and self._sink is not None:
            self._sink.close()                   # idempotent

    # ---- record construction --------------------------------------------------------
    def _in_space(self, dec):
        if self.diag.space == "physical":
            return torch.as_tensor(self.p.denorm_data(dec)).to(device=dec.device, dtype=dec.dtype)
        return dec

    def _pool(self, x):
        """Average-pool the last two dims."""
        if self.diag.pool <= 1:
            return x
        lead = x.shape[:-2]
        y = F.avg_pool2d(x.reshape(1, -1, *x.shape[-2:]), self.diag.pool, ceil_mode=True)
        return y.reshape(*lead, *y.shape[-2:])

    def _record(self, obs, i, k, step, s, xt, t, dx, r):
        """Keeps at most ~2 decoded fields on the GPU; large results are pooled and moved to host."""
        n_obs = obs.n
        with torch.enable_grad():
            xg = xt.detach().requires_grad_(True)
            dec0 = self.p.decode(self.p.x1(xg, t))
            y = self._predict(dec0, obs).flatten()[obs.idx]
        with torch.no_grad():
            ref = self._in_space(dec0.detach())
        del dec0

        grad_norm, footprint = [], []
        for n, (j, pos) in enumerate(zip(self._obs_ids, self._obs_pos)):
            (g,) = torch.autograd.grad(y[j], xg, retain_graph=n < len(self._obs_ids) - 1)
            gnorm = g.norm()
            grad_norm.append(gnorm)
            with torch.no_grad():
                delta = self.diag.fd_eps * xg.detach().norm()
                dec_p = self.p.decode(self.p.x1(xg.detach() + delta * g / (gnorm + 1e-12), t))
                # decoded-field change per unit change of observation j, member pos[0] only
                resp = (self._in_space(dec_p) - ref) / (delta * gnorm + 1e-12)
                footprint.append(self._pool(resp[pos[0]].abs()).cpu())
                del dec_p, resp
            del g

        y_before = y.detach().cpu()
        del y

        def rms(a):
            return a.pow(2).mean(dim=[0] + list(range(2, a.ndim))).sqrt()

        with torch.no_grad():
            z1 = self.p.x1(xt.detach() + dx, t)
            dec1 = self.p.decode(z1)
            ddec = self._in_space(dec1) - ref
            y_after = self._predict(dec1, obs).flatten()[obs.idx]
            rec = {
                "iteration": (i, k), "step": step, "s": float(s), "space": self.diag.space,
                "obs_index": list(self._obs_ids),
                "obs_pos": self._obs_pos,                            # (b, channel, [t], y, x)
                "obs_grad_norm": torch.stack(grad_norm).cpu(),
                "obs_footprint": torch.stack(footprint),             # (n_diag, C, [T], H', W')
                "dx_decoded": self._pool(ddec).cpu(),                # (B, C, [T], H', W')
                "dx_decoded_rms": rms(ddec).cpu(),
                "dx_latent_rms": rms(dx).cpu(),
                "resid_norm_before": r[:n_obs].norm().item(),
                "resid_norm_after": (obs.y[:n_obs] - y_after).norm().item(),
                "obs_target": obs.y[:n_obs].cpu(),
                "obs_before": y_before,
                "obs_after": y_after.cpu(),
                "obs_all_pos": self._all_pos,
            }
            if obs.n_bg:
                # background misfit in whitened (sigma) units, before and after this GN step
                sd = obs.var[n_obs:].sqrt()
                rec["bg_resid_rms_before"] = (r[n_obs:] / sd).pow(2).mean().sqrt().item()
                rec["bg_resid_rms_after"] = ((obs.y[n_obs:] - z1.flatten()) / sd).pow(2).mean().sqrt().item()

        del ref, dec1, ddec, xg, z1
        if self.diag.empty_cache and xt.is_cuda:
            torch.cuda.empty_cache()
        return rec