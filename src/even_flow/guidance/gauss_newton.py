from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch
from torch.func import jvp
from torch.nn.attention import sdpa_kernel, SDPBackend

from even_flow.guidance.problem import GuidanceProblem
from even_flow.guidance.operator import as_operator
from even_flow.guidance._common import initial_state, package_outputs, schedule_steps
from even_flow.guidance.config import DataConfig, GaussNewtonConfig, OutputConfig


@dataclass
class Observations:
    idx: torch.Tensor
    y: torch.Tensor            # (n_data + n_bg,)  real obs first, then background targets
    var: torch.Tensor          # same length
    member: torch.Tensor       # same length
    mask_shape: torch.Size
    batch_size: int
    n_bg: int = 0              # trailing background pseudo-observations

    @property
    def n(self) -> int:              # real observations only (original meaning)
        return self.idx.numel()

    @property
    def n_data(self) -> int:         # alias, kept for the _noise_var slicing
        return self.idx.numel()

    @property
    def n_rows(self) -> int:         # data + background rows in J
        return self.y.numel()


class GaussNewtonSolver:
    """
    Gauss-Newton data consistency, with renoising and exploration inspired by FLAIR
    (https://arxiv.org/abs/2506.02680).

    Batch members are treated as independent solves.
    """

    def __init__(self,
                 problem: GuidanceProblem,
                 config: Optional[GaussNewtonConfig] = None,
                 data: Optional[DataConfig] = None,
                 output: Optional[OutputConfig] = None):
        self.p = problem
        self.cfg = config or GaussNewtonConfig()
        self.data = data or DataConfig()
        self.output = output or OutputConfig()
        self.op = as_operator(self.data.A)

    # ---- public ---------------------------------------------------------------------
    def solve(self, guidance_masked, mask, batch_size: int = 1, mu_x=None, background=None,
              generator: Optional[torch.Generator] = None) -> dict:
        """
        guidance_masked, mask: (B or 1, C, *S_obs), NaN where unobserved in guidance_masked.
        mu_x:       initial normalised latent, (*latent_shape), (1, *) or (B, *).
        background: alternative to mu_x, normalised decoded data (needs problem.encode).
        """
        if self.op is not None:
            self.op.prepare(self.p)
        obs = self._prepare_observations(guidance_masked, mask, batch_size)
        have_bg = mu_x is not None or background is not None
        mu_x, e_hat = initial_state(self.p, batch_size, mu_x, background, self.cfg.strength, generator)
        obs = self._add_background(obs, mu_x, have_bg)

        try:
            self._on_start(obs)
            mu_x = self._run(obs, mu_x, e_hat, generator)
            out = package_outputs(self.p, mu_x, list(self.output.returns), self.output.unnorm_solve,
                                  observe=lambda dec: self._predict(dec, obs))
            self._on_finish(out)
            return out
        finally:
            self._on_cleanup()

    # ---- hooks for subclasses -------------------------------------------------------
    def _on_start(self, obs: Observations) -> None:
        pass

    def _on_update(self, obs, i, k, step, s, xt, t, dx, r) -> None:
        """Called after each Gauss-Newton step is computed, before it is applied."""

    def _on_finish(self, out: dict) -> None:
        pass

    def _on_cleanup(self) -> None:
        pass

    # ---- main loop ------------------------------------------------------------------
    def _run(self, obs, mu_x, e_hat, generator):
        cfg = self.cfg
        step_fn = self._step_inv if cfg.solve_method == "inv" else self._step_cg

        for i, step in enumerate(schedule_steps(cfg.num_steps, cfg.strength)):
            s = torch.tensor([(step + 0.5) / cfg.num_steps], device=self.p.device, dtype=torch.float32)
            t = 1 - s
            xt = t * mu_x + s * e_hat                      # renoise to level s
            s2 = cfg.prior_scale * s.pow(2)

            for k in range(cfg.final_gn_iters if step == 0 else cfg.gn_iters):
                dx, r = step_fn(obs, xt, t, s2)
                self._on_update(obs, i, k, step, s, xt, t, dx, r)
                xt = xt.detach() + dx
                if cfg.verbose:
                    print(f"Step {i}.{k} s={s.item():.3f}  raw|r|={r.norm().item():.4f}  "
                          f"whitened rms={(r / obs.var.sqrt()).pow(2).mean().sqrt().item():.3f}  "
                          f"|dx|/|xt|={(dx.norm() / xt.norm()).item():.4f}")

            with torch.no_grad():
                x1_hat = self.p.x1(xt, t)
                eps_hat = (xt - t * x1_hat) / s
                if cfg.eta > 0:
                    noise = torch.randn(eps_hat.shape, device=eps_hat.device, generator=generator)
                    eps_hat = (1 - cfg.eta ** 2) ** 0.5 * eps_hat + cfg.eta * noise
                mu_x, e_hat = x1_hat, eps_hat
        return mu_x

    # ---- Gauss-Newton steps ---------------------------------------------------------
    # dx = s2 J^T (s2 J J^T + R)^-1 r

    def _step_cg(self, obs, xt, t, s2):
        """Matrix-free: reverse mode for J^T, forward mode for J."""
        with torch.enable_grad():
            xg = xt.detach().requires_grad_(True)
            y_pred = self._h(xg, t, obs)
        x_const = xt.detach()

        def Jt(u):
            (g,) = torch.autograd.grad(y_pred, xg, grad_outputs=u, retain_graph=True)
            return g

        def J(v):
            # MATH backend because fused SDPA kernels lack forward AD
            with sdpa_kernel(SDPBackend.MATH):
                _, jv = jvp(lambda x: self._h(x, t, obs), (x_const,), (v,))
            return jv

        with torch.no_grad():
            r = obs.y - y_pred.detach()
            var = self._noise_var(obs, r, s2)
            c = self._cg(lambda c: s2 * J(Jt(c)) + var * c, r, obs)
            dx = self._clip(s2 * Jt(c), x_const)
        return dx.detach(), r

    def _step_inv(self, obs, xt, t, s2):
        """Dense: build J explicitly and factorise. Only practical for small n_obs and latents."""
        y0, G = self._jacobian(obs, xt, t)
        with torch.no_grad():
            r = obs.y - y0
            var = self._noise_var(obs, r, s2)
            Amat = s2 * (G @ G.T)
            Amat.diagonal().add_(var)
            L, info = torch.linalg.cholesky_ex(Amat)
            if info.item() == 0:
                c = torch.cholesky_solve(r.unsqueeze(-1), L).squeeze(-1)
            else:                                   # fallback if not numerically PD
                c = torch.linalg.solve(Amat, r)
            dx = self._clip((s2 * (G.T @ c)).view_as(xt), xt)
        return dx.detach(), r

    # ---- maths helpers --------------------------------------------------------------
    def _predict(self, dec, obs):
        """Decoded data -> observation space, restricted to the mask's channels."""
        y = self.op(dec, self.p) if self.op is not None else dec
        y = y[:, :obs.mask_shape[1]]
        if y.shape != obs.mask_shape:
            raise ValueError(f"Observation-space prediction {tuple(y.shape)} != mask {tuple(obs.mask_shape)}. "
                             "The mask must live in the output space of A.")
        return y

    def _h(self, xt, t, obs):
        z = self.p.x1(xt, t)
        y = self._predict(self.p.decode(z), obs).flatten()[obs.idx]
        return torch.cat([y, z.flatten()]) if obs.n_bg else y

    def _jacobian(self, obs, xt, t):
        """Returns (h(xt), G) with G = dh/dx of shape (n_obs, D)."""
        n, chunk = obs.n_rows, self.cfg.jacobian_chunk     # was obs.n
        with torch.enable_grad():
            xg = xt.detach().requires_grad_(True)
            y = self._h(xg, t, obs)
            rows = []
            for i in range(0, n, chunk):
                j = min(i + chunk, n)
                E = torch.zeros(j - i, n, device=xt.device, dtype=y.dtype)
                E[torch.arange(j - i, device=xt.device), torch.arange(i, j, device=xt.device)] = 1.0
                (g,) = torch.autograd.grad(y, xg, grad_outputs=E, is_grads_batched=True, retain_graph=True)
                rows.append(g.flatten(1))
        return y.detach(), torch.cat(rows)

    def _noise_var(self, obs, r, s2):
        var = obs.var * (1 + self.cfg.kappa * s2 / (1 - s2.sqrt()).clamp_min(0.1))
        nu = self.cfg.robust_nu
        if nu is not None:
            n = obs.n_data
            v = var[:n]
            var = torch.cat([v * (nu + r[:n] ** 2 / v) / (nu + 1), var[n:]])
        return var

    def _cg(self, matvec, b, obs):
        """Conjugate gradients with separate step sizes and stopping per batch member.
        The system is block diagonal over members, so this keeps unrelated solves unrelated."""
        member, B = obs.member, obs.batch_size

        def dot(u, v):
            return torch.zeros(B, dtype=u.dtype, device=u.device).index_add_(0, member, u * v)

        x = torch.zeros_like(b)
        r = b.clone()
        p = r.clone()
        rs = dot(r, r)
        b_norm = rs.sqrt()
        active = rs > 0
        for _ in range(self.cfg.cg_iters):
            if not active.any():
                break
            Ap = matvec(p)
            pAp = dot(p, Ap)
            active = active & (pAp > 0)
            a = torch.where(active, rs / torch.where(active, pAp, 1.0), 0.0)
            x = x + a[member] * p
            r = r - a[member] * Ap
            rs_new = dot(r, r)
            beta = torch.where(active, rs_new / torch.where(rs > 0, rs, 1.0), 0.0)
            p = r + beta[member] * p
            active = active & (rs_new.sqrt() >= self.cfg.cg_tol * b_norm)
            rs = rs_new
        return x

    def _clip(self, dx, xt):
        """Limit |dx| relative to |xt|, separately for each batch member."""
        if self.cfg.max_step_frac is None:
            return dx
        dims = tuple(range(1, dx.ndim))
        max_norm = self.cfg.max_step_frac * torch.linalg.vector_norm(xt, dim=dims, keepdim=True)
        dx_norm = torch.linalg.vector_norm(dx, dim=dims, keepdim=True)
        return dx * torch.clamp(max_norm / (dx_norm + 1e-12), max=1.0)

    # ---- setup ----------------------------------------------------------------------
    def _prepare_observations(self, guidance_masked, mask, B) -> Observations:
        dev = self.p.device
        m = torch.as_tensor(mask, device=dev, dtype=torch.float32) > 0.5
        C = m.shape[1]
        g = torch.as_tensor(guidance_masked, device=dev, dtype=torch.float32)[:, :C]
        if m.shape[0] not in (1, B):
            raise ValueError(f"mask batch {m.shape[0]} incompatible with batch_size={B}")
        shared = m.shape[0] == 1 and B > 1
        if shared:
            g, m = g.expand(B, *g.shape[1:]), m.expand(B, *m.shape[1:])

        idx = m.flatten().nonzero(as_tuple=True)[0]
        n_obs = idx.numel()
        if n_obs == 0:
            raise ValueError("Mask selects no observations. Check channel count and mask shape.")
        reps = B if shared else 1

        def per_obs(v, name):
            v = torch.as_tensor(v, device=dev, dtype=torch.float32)
            if v.ndim == 0:
                return v.expand(n_obs)
            if v.ndim == 1 and v.numel() == n_obs // reps:
                return v.repeat(reps)
            raise ValueError(f"{name} must be a scalar or have {n_obs // reps} entries "
                             f"(one per observation), got {tuple(v.shape)}")

        var = (per_obs(self.data.sigma_obs, "sigma_obs") ** 2
               + per_obs(self.data.sigma_A, "sigma_A") ** 2).clamp(min=1e-8)
        return Observations(idx=idx, y=g.flatten()[idx], var=var, member=idx // (m.numel() // B),
                            mask_shape=m.shape, batch_size=B)

    def _add_background(self, obs: Observations, mu_x, have_bg: bool) -> Observations:
        sig = self.data.sigma_bg
        if sig is None:
            return obs
        if not have_bg:
            raise ValueError("sigma_bg is set but no mu_x / background was given to anchor to.")
        sig = torch.as_tensor(sig, device=mu_x.device, dtype=torch.float32)
        var = (torch.broadcast_to(sig, mu_x.shape) ** 2).clamp(min=1e-8).flatten()
        D = mu_x[0].numel()
        member = torch.arange(obs.batch_size, device=mu_x.device).repeat_interleave(D)
        return replace(obs,
                       y=torch.cat([obs.y, mu_x.detach().float().flatten().clone()]),
                       var=torch.cat([obs.var, var]),
                       member=torch.cat([obs.member, member]),
                       n_bg=var.numel())