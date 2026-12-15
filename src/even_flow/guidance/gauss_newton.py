import numpy as np
from typing import List, Literal, Optional, Union, Sequence
from pathlib import Path

import torch
from torch.func import jvp
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from even_flow.guidance.problem import GuidanceProblem
from even_flow.guidance.operator import as_operator
from even_flow.guidance._common import initial_state, package_outputs, schedule_steps
from even_flow.guidance.diagnostics_store import DiagnosticsStore


class GaussNewtonSampler:
    """
    Solves using the Gauss-Newton method for data consistency.
    Renoising and exploration are inspired by the FLAIR paper (https://arxiv.org/abs/2506.02680)
    """

    def __init__(self, problem: GuidanceProblem, verbose=False):
        self.p = problem
        self.verbose = verbose

    def cg_solve(self, matvec, b, iters=8, tol=1e-4):
        """
        Solve Ax = b using the conjugate gradient method, where A is represented by the matvec function.
        """
        x = torch.zeros_like(b)
        r = b.clone(); p = r.clone(); rs = r @ r
        for _ in range(iters):
            Ap = matvec(p)
            pAp = p @ Ap
            if pAp <= 0:
                break
            a = rs / pAp
            x = x + a * p
            r = r - a * Ap
            rs_new = r @ r
            if rs_new.sqrt() < tol * b.norm():
                break
            p = r + (rs_new / rs) * p
            rs = rs_new
        return x

    def inference(self,
                  guidance_masked,
                  mask,
                  batch_size=1,
                  mu_x=None,
                  num_steps=50,
                  solve_method: Literal["cg", "inv"] = "cg",
                  sigma_obs: Union[float, torch.Tensor] = 0.05,
                  sigma_A: Union[float, torch.Tensor] = 0.0,
                  prior_scale: float = 1.0,
                  kappa: float = 0.0,
                  robust_nu: Optional[float] = None,
                  gn_iters: int = 1,
                  final_gn_iters: int = 2,
                  eta: float = 0.0,
                  A=None,
                  cg_iters: int = 8,
                  fd_eps: float = 1e-3,
                  max_step_frac=None,
                  unnorm_solve: bool = True,
                  returns: List[str] = ["z", "x"],
                  strength: float = 1.0,
                  background=None,
                  generator: Optional[torch.Generator] = None,
                  diagnostic_steps: Optional[Sequence[int]] = None,
                  diag_obs: Optional[Sequence[int]] = None,
                  diag_max_obs: int = 3,
                  diag_space: Literal["normalized", "physical"] = "normalized",
                  diag_pool: int = 1,
                  diagnostics_sink: Optional[Union[DiagnosticsStore, str, Path]] = None,
                  diag_empty_cache: bool = True,
                  
                  # params for exact steps at the end of the solve (for fields like rainfall)
                  exact_steps: bool = False,
                  n_exact_steps: int = 5,
                  max_retries: int = 4,
                  retry_eta: float = 0.3,
                  exact_tol: float = 0.0,):
        """
        Performs inference using the Gauss-Newton method.

        guidance_masked, mask: (B or 1, C, *S_obs) in observation space (NaN where unobserved in
            guidance_masked). A batch-1 mask is shared by all `batch_size` members.
        A: None, a callable / nn.Module, or an ObservationOperator mapping decoded data to observation
            space. A bare callable receives the normalised decoder output. The mask channels must be the
            first C outputs of A and its output shape must equal the mask shape.
        sigma_obs, sigma_A: scalar, or one entry per observation of a single mask element
            (see MaskResult.per_observation), in the units of A's output.
        mu_x: initial normalised latent (x1 estimate), (*latent_shape), (1, *) or (B, *).
        background: alternative to mu_x, normalised decoded data; needs problem.encode.
        strength: starting noise level in (0, 1]. 1 = start from pure noise. <1 = warm start: the
            background is re-noised to s ~= strength and only the last round(strength*num_steps) steps
            run. Requires mu_x or background.
        generator: torch.Generator for reproducible noise (must live on problem.device).
        returns: any of "z" (denormalised latent), "x" (decoded data), "y" (A applied to decoded data,
            in observation space, normalised-space input).
        diagnostic_steps: executed-step indices (negative allowed) at which to record diagnostics.
        diagnostics_sink: where diagnostics go when `diagnostic_steps` is set.
            None            -> kept in memory, returned as a list of dicts in out["diagnostics"]
                               (can exhaust RAM at full resolution).
            str / Path      -> a new DiagnosticsStore is created there (mode="w", so the directory must
                               not already hold a store), written in the background, then returned
                               reopened read-only (lazy / memory-mapped) in out["diagnostics"].
            DiagnosticsStore-> records are appended to it; it is flushed but left open for the caller
                               to close, and returned as out["diagnostics"].
        diag_empty_cache: call torch.cuda.empty_cache() after each diagnostic record to return the
            temporary decoded fields to the driver (small sync cost, only on diagnosed iterations).
        exact_steps: if True, in the last `n_exact_steps` executed steps a step is only committed if it
            lowers the whitened residual (RMS of r/sigma) of the decoded estimate. Otherwise the step is
            retried with part of the noise estimate resampled (up to `max_retries` times). If no attempt
            improves, the state is held and the next (lower-noise) step starts from it.
        retry_eta: fraction of e_hat replaced by fresh noise on a retry: e_try = sqrt(1-eta^2) e_hat + eta*eps.
        exact_tol: a candidate with whitened residual below this is accepted even if it isn't an
            improvement (stops hunting once "close enough"). 0 disables.
        Diagnostics are only recorded on the first attempt of a step. A per-step log is returned in
        out["exact_log"] when exact_steps is True.
        """
        B = batch_size
        dev = self.p.device
        C = np.shape(mask)[1]  # number of observation channels
        g = torch.as_tensor(guidance_masked, device=dev, dtype=torch.float32)[:, :C]
        m = torch.as_tensor(mask, device=dev, dtype=torch.float32)[:, :C] > 0.5
        if m.shape[0] not in (1, B):
            raise ValueError(f"mask batch {m.shape[0]} incompatible with batch_size={B}")
        shared_mask = m.shape[0] == 1 and B > 1
        if shared_mask:   # same observations for every ensemble member
            g, m = g.expand(B, *g.shape[1:]), m.expand(B, *m.shape[1:])
        obs_idx = m.flatten().nonzero(as_tuple=True)[0]
        n_obs = obs_idx.numel()
        assert n_obs > 0, "Mask selects no observations. Check channel count and mask shape."
        y_target = g.flatten()[obs_idx]

        reps = B if shared_mask else 1

        def per_obs(v, name):
            v = torch.as_tensor(v, device=dev, dtype=torch.float32)
            if v.ndim == 0:
                return v.expand(n_obs)
            if v.ndim == 1 and v.numel() == n_obs // reps:
                return v.repeat(reps)
            raise ValueError(f"{name} must be a scalar or have {n_obs // reps} entries "
                             f"(one per observation), got {tuple(v.shape)}")

        var0 = (per_obs(sigma_obs, "sigma_obs") ** 2 + per_obs(sigma_A, "sigma_A") ** 2).clamp(min=1e-8)

        mu_x, e_hat = initial_state(self.p, B, mu_x, background, strength, generator)

        op = as_operator(A)
        if op is not None:
            op.prepare(self.p)

        def predict(dec):
            """Decoded data -> observation space, restricted to the mask's channels."""
            y = op(dec, self.p) if op is not None else dec
            y = y[:, :C]
            if y.shape != m.shape:
                raise ValueError(f"Observation-space prediction {tuple(y.shape)} != mask {tuple(m.shape)}. "
                                 "The mask must live in the output space of A "
                                 "(batch_size, T, H, W must all match).")
            return y

        def h(x, t):
            x = self.p.x1(x, t)
            return predict(self.p.decode(x)).flatten()[obs_idx]

        def compute_var(r, s2):
            var = var0 * (1 + kappa * s2.sqrt().pow(2) / (1 - s2.sqrt()).clamp_min(0.1))
            if robust_nu is not None:
                var = var * (robust_nu + r ** 2 / var) / (robust_nu + 1)
            return var

        def clip_step(dx, xt):
            if max_step_frac is None:
                return dx
            max_norm = max_step_frac * xt.norm()
            return dx * torch.clamp(max_norm / (dx.norm() + 1e-12), max=1.0)  # no CPU sync

        def gn(xt, t, s2):
            # reverse-mode graph for Jt (first-order backward of efficient attention is fine)
            with torch.enable_grad():
                xg = xt.detach().requires_grad_(True)
                y_pred = h(xg, t)
            y0 = y_pred.detach()
            x_const = xt.detach()

            def Jt(u):
                (gx,) = torch.autograd.grad(y_pred, xg, grad_outputs=u, retain_graph=True)
                return gx.flatten()

            def J(v):
                # exact forward-mode JVP; MATH backend because fused SDPA kernels lack forward AD
                with sdpa_kernel(SDPBackend.MATH):
                    _, jv = jvp(lambda x: h(x, t), (x_const,), (v.view_as(x_const),))
                return jv

            with torch.no_grad():
                r = y_target - y0
                var = compute_var(r, s2)
                matvec = lambda c: s2 * J(Jt(c)) + var * c
                c = self.cg_solve(matvec, r, iters=cg_iters)
                dx = clip_step((s2 * Jt(c)).view_as(xg), xg)
            return dx.detach(), r

        def build_G(xt, t, chunk=512):
            """Returns (h(xt), G) with G = dh/dx of shape (n_obs, D)."""
            with torch.enable_grad():
                xg = xt.detach().requires_grad_(True)
                y = h(xg, t)
                rows = []
                for i in range(0, n_obs, chunk):
                    j = min(i + chunk, n_obs)
                    E = torch.zeros(j - i, n_obs, device=xt.device, dtype=y.dtype)
                    E[torch.arange(j - i, device=xt.device), torch.arange(i, j, device=xt.device)] = 1.0
                    (gx,) = torch.autograd.grad(y, xg, grad_outputs=E,
                                                is_grads_batched=True, retain_graph=True)
                    rows.append(gx.flatten(1))
            return y.detach(), torch.cat(rows)  # (n_obs,), (n_obs, D)

        def gn_inv(xt, t, s2):
            y0, G = build_G(xt, t)
            with torch.no_grad():
                r = y_target - y0                      # residual at xt, NOT G @ xt
                var = compute_var(r, s2)
                Amat = s2 * (G @ G.T)
                Amat.diagonal().add_(var)
                L, info = torch.linalg.cholesky_ex(Amat)
                if info.item() == 0:
                    c = torch.cholesky_solve(r.unsqueeze(-1), L).squeeze(-1)
                else:                                   # fallback if not numerically PD
                    c = torch.linalg.solve(Amat, r)
                dx = clip_step((s2 * (G.T @ c)).view_as(xt), xt)
            return dx.detach(), r

        step_fn = gn_inv if solve_method == "inv" else gn

        # ---- diagnostics (decoded space) -------------------------------------------------
        diagnostics = []          # only used when no sink is given
        diag_steps = None
        if diagnostic_steps is not None:
            n_run = len(schedule_steps(num_steps, strength))
            diag_steps = set()
            for k_ in diagnostic_steps:
                if not -n_run <= k_ < n_run:
                    raise ValueError(f"diagnostic step {k_} out of range for {n_run} executed steps")
                diag_steps.add(k_ % n_run)
            if diag_obs is None:
                diag_obs = np.unique(np.linspace(0, n_obs - 1, min(diag_max_obs, n_obs)).round().astype(int)).tolist()
            if any(not 0 <= j < n_obs for j in diag_obs):
                raise ValueError(f"diag_obs must be indices in [0, {n_obs})")
            # (batch member, channel, *spatial) of each diagnosed observation
            diag_pos = [tuple(int(v) for v in torch.unravel_index(obs_idx[j], m.shape)) for j in diag_obs]
            obs_all_pos = torch.stack(torch.unravel_index(obs_idx, m.shape), dim=1).cpu()  # (n_obs, ndim)

        # Open the sink only after all validation above, so a bad argument can't leak a writer thread.
        sink, own_sink = None, False
        if diag_steps is not None and diagnostics_sink is not None:
            own_sink = isinstance(diagnostics_sink, (str, Path))
            sink = DiagnosticsStore(diagnostics_sink, mode="w") if own_sink else diagnostics_sink

        def in_space(dec):
            if diag_space == "physical":
                out = torch.as_tensor(self.p.denorm_data(dec))
                return out.to(device=dec.device, dtype=dec.dtype)
            return dec

        def pool(x):  # (..., H, W) -> avg-pooled by diag_pool over the last two dims
            if diag_pool <= 1:
                return x
            lead = x.shape[:-2]
            y = F.avg_pool2d(x.reshape(1, -1, *x.shape[-2:]), diag_pool, ceil_mode=True)
            return y.reshape(*lead, *y.shape[-2:])

        def diagnose(i, k, step, s, xt, t, dx, r):
            """GPU-lean: at most ~2 decoded fields live on the GPU at once, every large result is
            pooled and moved to host immediately, and the autograd graph is freed on the last
            observation. Returns a dict of host tensors / python scalars."""
            with torch.enable_grad():
                xg = xt.detach().requires_grad_(True)
                dec0 = self.p.decode(self.p.x1(xg, t))
                y = predict(dec0).flatten()[obs_idx]
            with torch.no_grad():
                ref = in_space(dec0.detach())       # reference field, computed once and reused
            del dec0                                # the graph (via y) keeps what backward needs

            grad_norm, footprint = [], []
            n_diag = len(diag_obs)
            for n, (j, pos) in enumerate(zip(diag_obs, diag_pos)):
                # last observation: don't retain the graph, so its activations are freed right away
                (g_,) = torch.autograd.grad(y[j], xg, retain_graph=(n < n_diag - 1))
                gnorm = g_.norm()
                grad_norm.append(gnorm)             # stays on device; one sync after the loop
                with torch.no_grad():
                    delta = fd_eps * xg.detach().norm()
                    dec_p = self.p.decode(self.p.x1(xg.detach() + delta * g_ / (gnorm + 1e-12), t))
                    # decoded-field change per unit change of observation j, member b only
                    resp = (in_space(dec_p) - ref) / (delta * gnorm + 1e-12)
                    footprint.append(pool(resp[pos[0]].abs()).cpu())   # pool, then host
                    del dec_p, resp
                del g_
            
            obs_all_pos = torch.stack(torch.unravel_index(obs_idx, m.shape), dim=1).cpu()  # (n_obs, ndim)

            y_before = y.detach().cpu()

            del y                                   # drop any remaining graph reference

            with torch.no_grad():
                dec1 = self.p.decode(self.p.x1(xt.detach() + dx, t))
                ddec = in_space(dec1) - ref
                r_after = y_target - predict(dec1).flatten()[obs_idx]
                rms = lambda a: a.pow(2).mean(dim=[0] + list(range(2, a.ndim))).sqrt()
                # in diagnose(), in the final no_grad block
                y_after = predict(dec1).flatten()[obs_idx]
                r_after = y_target - y_after
                rec = {
                    "iteration": (i, k), "step": step, "s": float(s), "space": diag_space,
                    "obs_index": list(diag_obs),
                    "obs_pos": diag_pos,                                  # (b, channel, [t], y, x)
                    "obs_grad_norm": torch.stack(grad_norm).cpu(),        # ||dy_j/dxt|| in latent space, (n_diag,)
                    "obs_footprint": torch.stack(footprint),              # (n_diag, C, [T], H', W'), abs (host)
                    "dx_decoded": pool(ddec).cpu(),                       # (B, C, [T], H', W'), signed
                    "dx_decoded_rms": rms(ddec).cpu(),                    # (C,), unpooled
                    "dx_latent_rms": rms(dx).cpu(),                       # (Cz,)
                    "resid_norm_before": r.norm().item(),
                    "resid_norm_after": r_after.norm().item(),
                    # add to the returned dict
                    "obs_target": y_target.cpu(),
                    "obs_before": y_before,
                    "obs_after": y_after.cpu(),
                    "obs_all_pos": obs_all_pos,
                }

            del ref, dec1, ddec, r_after, xg
            if diag_empty_cache and xt.is_cuda:
                torch.cuda.empty_cache()
            return rec

        # ---- exact-step helpers ----------------------------------------------------------
        n_run = len(schedule_steps(num_steps, strength))
        exact_from = max(n_run - n_exact_steps, 0) if exact_steps else n_run + 1
        exact_log = []

        def whitened_rms(r):
            return (r / var0.sqrt()).pow(2).mean().sqrt()

        def current_resid(x1):
            """Whitened residual of an x1 estimate (already a clean latent, so no p.x1 call)."""
            with torch.no_grad():
                r_ = y_target - predict(self.p.decode(x1)).flatten()[obs_idx]
                return whitened_rms(r_).item()

        def advance(mu, e, i, step, s, t, s2, n_it, record):
            """One renoise + GN iterations + re-estimate. Returns (x1_hat, eps_hat)."""
            xt = t * mu + s * e
            for k in range(n_it):
                dx, r = step_fn(xt, t, s2)
                if record and diag_steps is not None and i in diag_steps:
                    rec = diagnose(i, k, step, s, xt, t, dx, r)
                    if sink is not None:
                        sink.append(rec)
                    else:
                        diagnostics.append(rec)
                    del rec
                xt = xt.detach() + dx

                if self.verbose:
                    print(f"Step {i}.{k} s={s.item():.3f}  raw|r|={r.norm().item():.4f}  "
                          f"whitened rms={whitened_rms(r).item():.3f}  "
                          f"|dx|/|xt|={(dx.norm() / xt.norm()).item():.4f}")

            with torch.no_grad():
                x1_hat = self.p.x1(xt, t)
                eps_hat = (xt - t * x1_hat) / s
                if eta > 0:
                    noise = torch.randn(eps_hat.shape, device=eps_hat.device, generator=generator)
                    eps_hat = (1 - eta ** 2) ** 0.5 * eps_hat + eta * noise
            return x1_hat, eps_hat

        # ---- solve loop starts here ------------------------------------------------------
        try:
            ref_resid = None   # whitened residual of the last committed estimate (exact phase only)
            for i, step in enumerate(schedule_steps(num_steps, strength)):
                s = torch.tensor([(step + 0.5) / num_steps], device=dev, dtype=torch.float32)
                t = 1 - s
                s2 = prior_scale * s.pow(2)
                n_it = final_gn_iters if step == 0 else gn_iters

                if i < exact_from:
                    mu_x, e_hat = advance(mu_x, e_hat, i, step, s, t, s2, n_it, record=True)
                    continue

                # ---- exact phase: commit only if the residual improves ----
                if ref_resid is None:
                    ref_resid = current_resid(mu_x)
                accepted, r_new = False, float("inf")
                for attempt in range(max_retries + 1):
                    if attempt == 0:
                        e_try = e_hat
                    else:
                        noise = torch.randn(e_hat.shape, device=e_hat.device,
                                            dtype=e_hat.dtype, generator=generator)
                        e_try = (1 - retry_eta ** 2) ** 0.5 * e_hat + retry_eta * noise
                    mu_new, e_new = advance(mu_x, e_try, i, step, s, t, s2, n_it, record=(attempt == 0))
                    r_new = current_resid(mu_new)
                    if self.verbose:
                        print(f"  exact step {i} attempt {attempt}: resid {ref_resid:.4f} -> {r_new:.4f}")
                    if r_new < ref_resid or r_new < exact_tol:
                        accepted = True
                        break

                exact_log.append({"i": i, "step": step, "attempts": attempt + 1, "accepted": accepted,
                                  "resid_before": ref_resid, "resid_after": r_new if accepted else ref_resid})
                if accepted:
                    mu_x, e_hat = mu_new, e_new
                    ref_resid = r_new
                # else: hold (mu_x, e_hat unchanged); the next step re-noises from here

            out = package_outputs(self.p, mu_x, returns, unnorm_solve, observe=predict)
            if exact_steps:
                out["exact_log"] = exact_log

            if diag_steps is not None:
                if sink is not None:
                    sink.flush()                    # all records on disk (re-raises writer errors)
                    if own_sink:
                        sink.close()
                        out["diagnostics"] = DiagnosticsStore(diagnostics_sink)   # read-only, lazy
                    else:
                        out["diagnostics"] = sink   # caller owns it and closes it
                else:
                    out["diagnostics"] = diagnostics
            return out
        finally:
            # if the solve (or a write) failed, don't leak the writer thread; close() is idempotent
            if own_sink and sink is not None:
                sink.close()